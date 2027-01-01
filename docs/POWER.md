<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Four cards at 250 W

Anemone v0.0.24-beta on four CMP 170HX with FITQ 2.0 maps and with an EXL3 map, once limited to 150 W a card and once to 250 W. Everything else is the same:
the program, the commands, the cards (74 SM cores, PCIe Gen2 x16) and the test programs. The RTX PRO 6000 in the same machine did no work.
The tables at 150 W are in [PRESETS.md](PRESETS.md) and, for EXL3, in the [comparison matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#tp4_exl3-on-checkpoint-1214), those beside other engines in [ENGINES.md](ENGINES.md).

On this page:

- [In short](#in-short)
- [150 W and 250 W side by side](#150-w-and-250-w-side-by-side)
- [Clock, draw and temperature](#clock-draw-and-temperature)
- [The 2.60 bpw map at 250 W](#the-260-bpw-map-at-250-w)
- [The 3.25 bpw map at 250 W](#the-325-bpw-map-at-250-w)
- [TP4_EXL3 at 250 W](#tp4_exl3-at-250-w)
- [How it was measured](#how-it-was-measured)

## In short

**PP4_FITQ2 gains most from 250 W.** With the 2.60 map a cold prompt of 60,000 tokens takes 11,282 ms (5,318 tok/s) instead of 13,501 ms (4,444 tok/s), and four users'
stories together reach 243.3 tokens a second instead of 206.1. One user there writes no faster
(94.1 in both); with the 3.25 map one user gets 102.0 instead of 98.2.

**On TP4_FITQ2 the gain is smaller:** 8,803 ms (6,816 tok/s) instead of 9,724 ms (6,170 tok/s) for 60,000 tokens (both v0.0.24-beta), 156.9 tokens a second instead of 151.1 for one story.

**The fastest of these presets for a long prompt** is PP4_FITQ2 for long prompts: 5,175 ms (11,593 tok/s) at 250 W, 5,917 ms (10,140 tok/s) at 150 W.

**TP4_EXL3** reads 60,000 tokens in 14,508 ms (4,136 tok/s) instead of 16,391 ms (3,660 tok/s), and writes one C program at 312.6 tokens a second instead of 282.9.

**The answers are the same.** On the 54 short prompts every logit equals that at 150 W.

## 150 W and 250 W side by side

Cold prompts, first token in ms (tok/s), 150 W → 250 W:

| Preset, map | 2,000 tokens | 8,000 tokens | 60,000 tokens |
| --- | ---: | ---: | ---: |
| TP4_FITQ2, 2.60 | 794 (2,519)\* → 761 (2,627) | 1,997 (4,005)\* → 1,887 (4,240) | 9,724 (6,170)\* → 8,803 (6,816) |
| TP4_FITQ2, fast, 2.60 | 767 (2,607)\* → 747 (2,677) | 1,394 (5,740)\* → 1,335 (5,995) | 8,041 (7,462)\* → 7,731 (7,761) |
| PP4_FITQ2, 2.60 | 780 (2,565) → 667 (2,999) | 2,196 (3,644) → 1,842 (4,342) | 13,501 (4,444) → 11,282 (5,318) |
| PP4_FITQ2, fast, 2.60 | 783 (2,554) → 666 (3,004) | 2,067 (3,870) → 1,728 (4,630) | 11,467 (5,233) → 9,605 (6,247) |
| PP4_FITQ2, long prompts, 2.60 | 737 (2,713) → 673 (2,972) | 1,470 (5,444) → 1,298 (6,164) | 5,917 (10,140) → 5,175 (11,593) |
| TP4_FITQ2, 3.25 | 812 (2,464)\* → 772 (2,591) | 2,079 (3,847)\* → 1,955 (4,091) | 10,024 (5,986)\* → 9,007 (6,662) |
| TP4_FITQ2, fast, 3.25 | 783 (2,555)\* → 758 (2,640) | 1,974 (4,053)\* → 1,882 (4,251) | 9,062 (6,621)\* → 8,343 (7,192) |
| PP4_FITQ2, 3.25 | 779 (2,568) → 648 (3,087) | 2,117 (3,779) → 1,777 (4,502) | 11,588 (5,178) → 9,717 (6,175) |
| PP4_FITQ2, fast, 3.25 | 781 (2,560) → 649 (3,083) | 2,025 (3,952) → 1,695 (4,719) | 10,967 (5,471) → 9,183 (6,534) |
| PP4_FITQ2, long prompts, 3.25 | 830 (2,410) → 744 (2,687) | 1,780 (4,493) → 1,521 (5,260) | 7,356 (8,157) → 6,291 (9,537) |
| TP4_EXL3, 2.9 | 1,447 (1,382) → 1,369 (1,461) | 3,239 (2,470) → 2,961 (2,702) | 16,391 (3,660) → 14,508 (4,136) |

\* outdated: v0.0.24-beta, as the 250 W figure beside it. v0.0.27-beta at 150 W takes for 2,000 and 60,000 tokens 692 (2,889) and 9,496 (6,319), fast 662 (3,021) and 7,918 (7,578) with the 2.60 map, 712 (2,808) and 9,894 (6,064), fast 701 (2,853) and 8,948 (6,705) with the 3.25 map; not measured at 250 W.

Writing, tokens a second, 150 W → 250 W:

| Preset, map | One user, a story | A C program | Prose | 4 users, a story each | 4 users, a program each | 3 writers beside a cold 60K | Fraser |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP4_FITQ2, 2.60 | 151.1 → 156.9 | 370.5 → 390.2 | 226.1 → 237.2 | 351.2 → 371.6 | 553.2 → 580.2 | 89.0 → 97.4 | 311.8 → 324.8 |
| TP4_FITQ2, fast, 2.60 | 151.2 → 157.8 | 371.1 → 392.0 | 226.0 → 237.8 | 351.3 → 371.8 | 552.3 → 583.1 | 88.7 → 97.4 | 307.2 → 327.4 |
| PP4_FITQ2, 2.60 | 94.1 → 94.1 | 234.9 → 235.8 | 135.0 → 135.2 | 206.1 → 243.3 | 520.1 → 601.3 | 153.5 → 184.6 | 191.7 → 195.2 |
| PP4_FITQ2, fast, 2.60 | 94.2 → 94.3 | 235.3 → 236.2 | 135.3 → 135.5 | 205.4 → 243.7 | 503.4 → 596.9 | 156.0 → 183.9 | 188.5 → 192.7 |
| PP4_FITQ2, long prompts, 2.60 | 92.3 → 92.3 | 230.3 → 230.6 | 133.0 → 132.2 | 204.1 → 238.1 | 488.8 → 557.5 | 91.0 → 102.7 | 187.0 → 187.9 |
| TP4_FITQ2, 3.25 | 140.5 → 147.2 | 377.1 → 399.1 | 222.2 → 234.8 | not served | not served | not served | 295.4 → 319.2 |
| TP4_FITQ2, fast, 3.25 | 140.7 → 147.1 | 377.7 → 399.4 | 222.8 → 234.8 | not served | not served | not served | 290.9 → 311.1 |
| PP4_FITQ2, 3.25 | 98.2 → 102.0 | 236.3 → 239.9 | 142.8 → 147.4 | not served | not served | not served | 199.8 → 203.3 |
| PP4_FITQ2, fast, 3.25 | 98.4 → 102.0 | 236.7 → 240.0 | 142.9 → 147.4 | not served | not served | not served | 199.4 → 198.2 |
| PP4_FITQ2, long prompts, 3.25 | 98.6 → 102.3 | 234.9 → 237.7 | 142.4 → 146.6 | not served | not served | not served | 192.7 → 199.1 |
| TP4_EXL3, 2.9 | 114.7 → 122.5 | 282.9 → 312.6 | 162.2 → 176.6 | not served | not served | not served | 219.6 → 243.7 |

## Clock, draw and temperature

At 250 W a card. Reading is six cold prompts of 60,000 tokens up to their first token, writing the answers of the Fraser test. The draw is the median of the
four cards together, without the rest of the machine. The temperatures are the highest of any of the four. Tokens a joule also count the
idle RTX PRO 6000, about 15 W.

PP4_FITQ2 does not load its cards evenly while it reads: with the 2.60 map they draw 251, 158, 63 and 58 W. The first of them is at its
limit of 250 W. The preset for long prompts draws 192, 225, 254 and 239 W.

| Preset, map | Reading: draw, W | clock, MHz | GPU / memory, °C | tokens a joule | Writing: draw, W | clock, MHz | GPU / memory, °C | tokens a joule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP4_FITQ2, 2.60 | 946 | 1,455 | 68 / 67 | 7.3 | 754 | 1,470 | 64 / 67 | 0.43 |
| TP4_FITQ2, fast, 2.60 | 860 | 1,470 | 67 / 67 | 9.0 | 749 | 1,470 | 64 / 67 | 0.43 |
| PP4_FITQ2, 2.60 | 509 | 1,455 | 64 / 68 | 9.7 | 497 | 1,470 | 56 / 65 | 0.39 |
| PP4_FITQ2, fast, 2.60 | 604 | 1,455 | 63 / 66 | 11.4 | 490 | 1,470 | 58 / 66 | 0.39 |
| PP4_FITQ2, long prompts, 2.60 | 814 | 1,425 | 61 / 63 | 14.2 | 472 | 1,470 | 56 / 63 | 0.39 |
| TP4_FITQ2, 3.25 | 947 | 1,455 | 68 / 67 | 7.1 | 751 | 1,470 | 62 / 66 | 0.41 |
| TP4_FITQ2, fast, 3.25 | 931 | 1,455 | 67 / 67 | 7.7 | 746 | 1,470 | 62 / 66 | 0.41 |
| PP4_FITQ2, 3.25 | 594 | 1,455 | 64 / 67 | 11.1 | 587 | 1,470 | 59 / 65 | 0.33 |
| PP4_FITQ2, fast, 3.25 | 515 | 1,455 | 66 / 68 | 12.0 | 578 | 1,470 | 59 / 65 | 0.34 |
| PP4_FITQ2, long prompts, 3.25 | 656 | 1,425 | 67 / 67 | 13.4 | 620 | 1,470 | 59 / 65 | 0.32 |
| TP4_EXL3, 2.9 | 950 | 1,440 | 73 / 72 | 4.4 | 828 | 1,455 | 69 / 70 | 0.29 |

## The 2.60 bpw map at 250 W

The best figure of a row is in bold.

### First token, 2.60

| Prompt tokens, ms (tok/s) | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 | 55 (733) | 54 (735) | 56 (720) | 55 (723) | **54 (746)** |
| 500 | 371 (1,349) | **209 (2,389)** | 322 (1,553) | 321 (1,555) | 301 (1,660) |
| 1,000 | 560 (1,785) | **550 (1,817)** | 557 (1,795) | 555 (1,801) | 554 (1,805) |
| 2,000 | 761 (2,627) | 747 (2,677) | 667 (2,999) | **666 (3,004)** | 673 (2,972) |
| 2,700 | 1,033 (2,613) | **656 (4,117)** | 868 (3,109) | 785 (3,439) | 766 (3,524) |
| 4,000 | 1,314 (3,045) | **828 (4,833)** | 1,236 (3,237) | 1,055 (3,791) | 922 (4,337) |
| 8,000 | 1,887 (4,240) | 1,335 (5,995) | 1,842 (4,342) | 1,728 (4,630) | **1,298 (6,164)** |
| 16,000 | 2,926 (5,468) | 2,301 (6,954) | 3,280 (4,879) | 3,001 (5,331) | **2,170 (7,374)** |
| 32,000 | 5,129 (6,238) | 4,269 (7,496) | 6,235 (5,133) | 5,397 (5,930) | **3,180 (10,064)** |
| 60,000 | 8,803 (6,816) | 7,731 (7,761) | 11,282 (5,318) | 9,605 (6,247) | **5,175 (11,593)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

### Writing, 2.60

| Tokens a second, together | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| One user, a story | 156.9 | **157.8** | 94.1 | 94.3 | 92.3 |
| One user, a C program | 390.2 | **392.0** | 235.8 | 236.2 | 230.6 |
| One user, an explanation in prose | 237.2 | **237.8** | 135.2 | 135.5 | 132.2 |
| 2 users, a story each | 242.5 | **243.3** | 176.2 | 176.8 | 167.3 |
| 3 users, a story each | **323.8** | 323.7 | 233.7 | 233.4 | 224.5 |
| 4 users, a story each | 371.6 | **371.8** | 243.3 | 243.7 | 238.1 |
| 5 users, a story each | not served | not served | **245.9** | 245.5 | 242.4 |
| 8 users, a story each | not served | not served | **302.4** | 301.4 | not served |
| 10 users, a story each | not served | not served | **318.4** | not served | not served |
| 2 users, a program each | 436.3 | **439.1** | 365.6 | 366.4 | 354.8 |
| 4 users, a program each | 580.2 | 583.1 | **601.3** | 596.9 | 557.5 |
| 4 users, a story each, all writing | 378.7 | **379.9** | 254.6 | 254.8 | 249.2 |
| 8 users, a story each, all writing | not served | not served | **304.0** | 303.2 | not served |

| Three users write, a cold prompt of 60K tokens arrives | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| The three together while it is read, tokens a second | 97.4 | 97.4 | **184.6** | 183.9 | 102.7 |
| The first token of the prompt, s (tok/s) | 15.34 (3,993) | 13.86 (4,418) | 20.24 (3,026) | 17.51 (3,496) | **7.88 (7,771)** |
| The longest wait of a writer between two pieces of text, ms | 341 | 334 | **53** | 65 | 227 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

### MIA and Fraser, 2.60

MIA with several users: each user / all together.

| MIA, tokens a second | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| JSON-like text, 1 user | **431.8** | 426.3 | 251.4 | 251.8 | 245.7 |
| JSON-like text, 2 users | 284.3 / 546.0 | **284.5 / 546.3** | 250.9 / 493.8 | 251.4 / 494.7 | 238.5 / 468.1 |
| JSON-like text, 4 users | 200.6 / 761.8 | **200.8 / 763.1** | 187.4 / 728.3 | 187.9 / 729.9 | 175.5 / 683.1 |
| JSON-like text, 8 users | not served | not served | 100.2 / 788.2 | **100.4 / 790.2** | not served |
| Code, 1 user | **382.3** | 382.1 | 204.9 | 205.2 | 200.1 |
| Code, 2 users | 234.0 / 312.4 | 234.2 / 313.2 | 194.7 / 326.3 | **194.9 / 327.9** | 193.6 / 326.3 |
| Code, 4 users | 132.8 / 385.3 | 133.1 / 386.1 | 161.9 / 514.7 | **162.6 / 516.8** | 153.9 / 500.3 |
| Code, 8 users | not served | not served | 91.6 / 606.2 | **91.7 / 607.3** | not served |
| Prose, 1 user | 235.5 | **236.0** | 134.6 | 134.7 | 131.6 |
| Prose, 2 users | 177.2 / 344.2 | **177.4 / 344.7** | 134.0 / 264.4 | 134.1 / 264.6 | 130.0 / 256.7 |
| Prose, 4 users | **121.9 / 463.5** | 121.4 / 459.3 | 105.7 / 417.9 | 106.1 / 419.1 | 99.1 / 392.0 |
| Prose, 8 users | not served | not served | 66.6 / 527.7 | **66.8 / 529.2** | not served |

| Fraser | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tokens a second, median of five | 324.8 | **327.4** | 195.2 | 192.7 | 187.9 |
| Lowest to highest | 312.8 to 337.9 | 312.4 to 344.3 | 187.2 to 207.0 | 188.6 to 199.8 | 181.4 to 194.1 |
| First token, ms (tok/s) | 1,018 (2,627) | **643 (4,157)** | 928 (2,882) | 804 (3,328) | 808 (3,311) |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

### Quality, 2.60

The 54 short prompts at 250 W, the same as at 150 W.

| 54 short prompts | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss (original 0.0859) | **0.1029** | 0.1031 | 0.1034 | 0.1034 | 0.1034 |
| Same first choice as the original, % | 97.39 | **97.40** | 97.35 | 97.35 | 97.35 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone capture --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone capture --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --exactness=fast --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=2048`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/balanced/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=49`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
4. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

</details>

## The 3.25 bpw map at 250 W

The best figure of a row is in bold.

### First token, 3.25

| Prompt tokens, ms (tok/s) | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 | 75 (531) | 75 (531) | **57 (701)** | 57 (698) | 61 (651) |
| 500 | 405 (1,234) | 406 (1,232) | **320 (1,564)** | 321 (1,556) | 352 (1,421) |
| 1,000 | 589 (1,697) | 581 (1,721) | **545 (1,836)** | 546 (1,833) | 626 (1,598) |
| 2,000 | 772 (2,591) | 758 (2,640) | **648 (3,087)** | 649 (3,083) | 744 (2,687) |
| 2,700 | 1,056 (2,558) | 1,044 (2,586) | 804 (3,360) | **770 (3,506)** | 809 (3,338) |
| 4,000 | 1,347 (2,970) | 1,324 (3,022) | 1,080 (3,703) | 1,038 (3,852) | **988 (4,050)** |
| 8,000 | 1,955 (4,091) | 1,882 (4,251) | 1,777 (4,502) | 1,695 (4,719) | **1,521 (5,260)** |
| 16,000 | 3,021 (5,296) | 2,855 (5,604) | 3,071 (5,209) | 2,910 (5,498) | **2,318 (6,901)** |
| 32,000 | 5,263 (6,080) | 4,928 (6,493) | 5,478 (5,842) | 5,184 (6,173) | **3,773 (8,481)** |
| 60,000 | 9,007 (6,662) | 8,343 (7,192) | 9,717 (6,175) | 9,183 (6,534) | **6,291 (9,537)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2_325` the 3.25 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### Writing, 3.25

| Tokens a second, together | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| One user, a story | **147.2** | 147.1 | 102.0 | 102.0 | 102.3 |
| One user, a C program | 399.1 | **399.4** | 239.9 | 240.0 | 237.7 |
| One user, an explanation in prose | **234.8** | **234.8** | 147.4 | 147.4 | 146.6 |
| 2 users, a story each | not served | not served | 167.7 | **167.9** | 145.6 |
| 2 users, a program each | not served | not served | 373.4 | **373.5** | 308.4 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2_325` the 3.25 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### MIA and Fraser, 3.25

MIA with several users: each user / all together.

| MIA, tokens a second | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| JSON-like text, 1 user | 418.3 | **424.4** | 231.0 | 230.7 | 228.5 |
| JSON-like text, 2 users | not served | not served | 230.6 / 454.3 | **230.6 / 454.5** | 177.2 / 350.6 |
| JSON-like text, 4 users | not served | not served | not served | not served | not served |
| JSON-like text, 8 users | not served | not served | not served | not served | not served |
| Code, 1 user | 301.9 | **306.2** | 199.3 | 199.4 | 197.4 |
| Code, 2 users | not served | not served | **183.6 / 309.4** | 183.8 / 309.3 | 149.4 / 256.5 |
| Code, 4 users | not served | not served | not served | not served | not served |
| Code, 8 users | not served | not served | not served | not served | not served |
| Prose, 1 user | **234.7** | **234.7** | 147.6 | 147.5 | 146.7 |
| Prose, 2 users | not served | not served | 133.0 / 262.4 | **133.1 / 262.7** | 103.1 / 204.2 |
| Prose, 4 users | not served | not served | not served | not served | not served |
| Prose, 8 users | not served | not served | not served | not served | not served |

| Fraser | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tokens a second, median of five | **319.2** | 311.1 | 203.3 | 198.2 | 199.1 |
| Lowest to highest | 311.8 to 323.6 | 308.6 to 324.1 | 197.3 to 205.4 | 192.5 to 204.5 | 193.6 to 201.4 |
| First token, ms (tok/s) | 1,064 (2,515) | 1,057 (2,532) | 823 (3,254) | **798 (3,355)** | 837 (3,196) |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2_325` the 3.25 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 3.25 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=multiple --wide_rows=2048 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_long`, 3.25 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --concurrency=single --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

### Quality, 3.25

The 54 short prompts at 250 W, the same as at 150 W.

| 54 short prompts | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss (original 0.0859) | **0.0956** | **0.0956** | 0.0970 | 0.0970 | 0.0970 |
| Same first choice as the original, % | **97.87** | **97.87** | 97.73 | 97.73 | 97.73 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2_325` the 3.25 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 3.25 map | `anemone capture --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --wide_rows=2048 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 3.25 map | `anemone capture --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --wide_rows=2048 --rows=8 --card_memory_kept_free_mib=0 --tp_draft_layers=1 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 3.25 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --wide_rows=2048 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 3.25 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_long`, 3.25 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2_325 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..6: card 0; layers 7..13: card 1; layers 14..23: card 2; layers 24..28: card 0; layers 29..31: card 1; layers 32..39: card 3; head: card 3; draft head: card 3" --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
2. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
3. `pp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/single/balanced; it sets `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--rows=8`, `--draft_block=7`, `--draft_positions=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--draft_session_acceptance=0`

</details>

## TP4_EXL3 at 250 W

With LibertAIDAI's 2.9 bpw map and two sessions. The best figure of a row is in bold.

| Prompt tokens, ms (tok/s) | 150 W | 250 W |
| --- | ---: | ---: |
| 40 | 100 (400) | **93 (430)** |
| 500 | 659 (759) | **616 (811)** |
| 1,000 | 1,065 (939) | **1,012 (988)** |
| 2,000 | 1,447 (1,382) | **1,369 (1,461)** |
| 2,700 | 1,546 (1,746) | **1,453 (1,858)** |
| 4,000 | 1,973 (2,027) | **1,836 (2,179)** |
| 8,000 | 3,239 (2,470) | **2,961 (2,702)** |
| 16,000 | 5,220 (3,065) | **4,693 (3,409)** |
| 32,000 | 9,376 (3,413) | **8,367 (3,824)** |
| 60,000 | 16,391 (3,660) | **14,508 (4,136)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 1 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`

</details>

| Writing, tokens a second | 150 W | 250 W |
| --- | ---: | ---: |
| One story | 114.7 | **122.5** |
| One C program | 282.9 | **312.6** |
| One explanation | 162.2 | **176.6** |
| Two stories together | 172.1 | **191.3** |
| Two programs together | 315.7 | **352.9** |
| One writer beside a cold 60K prompt | 21.7 | **24.0** |
| First token of that prompt, s (tok/s) | 20.80 (2,944) | **18.47 (3,316)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 1 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`

</details>

MIA with two users: each user / both together.

| MIA, tokens a second | 150 W | 250 W |
| --- | ---: | ---: |
| JSON-like text, 1 user | 321.9 | **344.9** |
| JSON-like text, 2 users | 225.5 / 443.6 | **247.3 / 486.2** |
| JSON-like text, 4 users | not served | not served |
| JSON-like text, 8 users | not served | not served |
| Code, 1 user | 266.9 | **292.4** |
| Code, 2 users | 181.4 / 329.1 | **201.0 / 365.0** |
| Code, 4 users | not served | not served |
| Code, 8 users | not served | not served |
| Prose, 1 user | 162.2 | **176.4** |
| Prose, 2 users | 129.5 / 257.3 | **143.3 / 284.7** |
| Prose, 4 users | not served | not served |
| Prose, 8 users | not served | not served |

| Fraser | 150 W | 250 W |
| --- | ---: | ---: |
| Tokens a second, median of five | 219.6 | **243.7** |
| Lowest to highest | 214.3 to 227.4 | 238.2 to 248.2 |
| First token, ms (tok/s) | 1,613 (1,659) | **1,508 (1,776)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `model.exl3map` is LibertAIDAI's EXL3 map

| Preset | Full server command | Profile |
| --- | --- | --- |
| TP4_EXL3, 2.9 bpw | `anemone serve --placement=tp4_exl3 --exl3_unrated_map=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 1 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`

</details>

On the 54 short prompts it has the same first choice as the original at 96.69 % of the positions and a loss of 0.1134 (original 0.0859), the same at both limits.

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 250 W. The RTX PRO 6000 in the same machine was limited to its minimum of 150 W and did no work
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `model.exl3map` is LibertAIDAI's EXL3 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result

| Preset | Full server command | Profile |
| --- | --- | --- |
| TP4_EXL3, 2.9 bpw | `anemone capture --placement=tp4_exl3 --exl3_unrated_map=1 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/model.exl3map` | 1 |

What each profile sets. A word of the command wins over its profile:

1. `tp4_exl3`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--wide_rows=1024`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,12,12,16,24,32,48`, `--batch_verifiers=1,2,2,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`

</details>

## How it was measured

- One engine and one test at a time. Before each run the kit set the limits, read them back and watched them; afterwards it put 150 W and 400 W back.
- First tokens: three prompts a length in each of two starts, nothing reused. A figure is the mean of the two starts' medians.
- Writing: two starts. Stories and programs have 256 tokens, explanations 400. MIA and Fraser: one start.
- All at temperature 0 with thinking off, 1,048,576 tokens a session.
- Quality: the 54 short prompts ran again at 250 W. Every logit is the same as at 150 W, so the two long sets were not repeated: their
  scores in [PRESETS.md](PRESETS.md#quality-against-the-original-weights) hold for both limits.
- In brackets, a prompt's tokens a second are its tokens divided by the wait for its first token.
