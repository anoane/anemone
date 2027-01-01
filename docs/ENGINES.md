<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Anemone, TensorFold and MoNaiZi-170HX on the same cards

Anemone v0.0.24-beta with a FITQ 2.0 map (TP4_FITQ2 and PP4_FITQ2) and
[TensorFold](https://github.com/ashhart/TensorFold) with
[Morrowmake's recipe](https://github.com/Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold). Both ran on 30 December 2026 on
the same four CMP 170HX at 150 W, with the same model (DeepSeek-V4.1-Flash-1214), the same
[2.60 bpw map](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) and the same test programs.

[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX), Zack's engine in Rust, ran on the same day with the original weights, on the same four cards and
an RTX PRO 6000 limited to 400 W. It stands beside [Anemone's five-card starts](#five-cards-with-the-rtx-pro-6000).

Anemone's four-card presets at 250 W a card are in [POWER.md](POWER.md).

On this page:

- [In short](#in-short)
- [What differs](#what-differs)
- [Four cards at 150 W](#four-cards-at-150-w)
- [Five cards, with the RTX PRO 6000](#five-cards-with-the-rtx-pro-6000)
- [How it was measured](#how-it-was-measured)
- [Credits](#credits)

## In short

### Four cards: TensorFold and Anemone

**TensorFold reads prompts faster.** From 500 tokens on its first token comes sooner than that of every Anemone start on four cards. A
prompt of 8,000 tokens takes it 1,031 ms (7,757 tok/s), against 1,886 ms (4,242 tok/s) on TP4_FITQ2, 1,732 ms (4,618 tok/s) with
`--prefill_row_owners=1` and 1,383 ms (5,785 tok/s) with fast. At
60,000 tokens it is 5,599 ms (10,715 tok/s); PP4_FITQ2 for long prompts is close with 5,917 ms (10,140 tok/s). It also takes more
users: 16 writing at once reach 574.1 tokens a second.

**Anemone writes stories and programs faster for one to four users, TensorFold explanations in prose.** On TP4_FITQ2 one user's story runs at 151.1 tokens
a second against 133.4, a program at 370.5 against 355.9, Fraser's answer at
311.8 against 287.8. Four users' stories together reach 351.2 against 304.0.
One user's explanation in prose runs at 226.1 against 230.3.

**Anemone keeps writing while it reads.** When a cold prompt of 60K tokens arrives beside three writers, they go on with
153.5 tokens a second together on PP4_FITQ2 and 89.0 on TP4_FITQ2. On TensorFold
they wait until the prompt is read, up to 5,784 ms, and the prompt is ready much sooner:
5.74 s (10,661 tok/s) against 25.02 s (2,447 tok/s) and 16.51 s (3,709 tok/s).

**Quality is close**, because both read the same map: a loss of 0.1030 and 0.1029 on the short prompts,
0.3619 and 0.3603 on the 28 long ones, 0.3904 and 0.3892 on the 54 others. Anemone makes the
original's first choice a little more often.

### Five cards: MoNaiZi-170HX and Anemone

**On the same original weights MoNaiZi-170HX reads prompts faster and is faster for one user.** It reads a cold prompt of 60,000 tokens in
6,385 ms (9,397 tok/s), Anemone's PP5 in 10,288 ms (5,832 tok/s) and with fast in 9,075 ms (6,611 tok/s); 8,000 tokens in 1,138 ms (7,028 tok/s) against
2,082 ms (3,842 tok/s), 2,000 in 573 ms (3,488 tok/s) against 661 ms (3,027 tok/s). One user's story runs at
124.5 tokens a second against 117.0, a program at 301.5 against 257.8,
an explanation at 172.5 against 147.0. It also takes 16 users, PP5 six. On the 54 short prompts it stays
a little closer to the original too, with a loss of 0.0918 against 0.0930.

**Anemone is faster for several users, and keeps writing beside a long prompt.** Two users' stories together reach 206.1 on PP5 against
182.8, four 321.8 against 270.3, four programs 615.5 against 521.5. Two programs run about
equally fast (365.3 against 369.3). With a FITQ 2.0 map PP5_FITQ2 takes 18 users: eight reach 501.4 against 368.0, sixteen 675.9 against
480.8. Beside a cold 60K prompt three writers go on with 158.7 tokens a second together on PP5 and
26.1 on MoNaiZi-170HX, which has the prompt ready sooner: 14.09 s (4,346 tok/s) against 16.55 s (3,700 tok/s).

**With the smaller 2.60 map and fast, TP4_FITQ2 with the PRO reads faster than MoNaiZi-170HX from 500 tokens on** and writes faster for one to four users.
8,000 tokens take it 1,033 ms (7,745 tok/s) against 1,138 ms (7,028 tok/s), 60,000 take 5,888 ms (10,191 tok/s) against 6,385 ms (9,397 tok/s). That comparison is not
like for like: the map loses some quality, 0.1031 against 0.0918 on the short prompts, where the original has 0.0859.

## What differs

| | Anemone | TensorFold | MoNaiZi-170HX |
| --- | --- | --- | --- |
| Version | v0.0.24-beta, `fd62ef87` | recipe `507a1358`, ten patches on TensorFold `ccce693d` | `05327f93` with patches of ours |
| Cards here | four CMP 170HX, or those and the PRO | four CMP 170HX | four CMP 170HX and the PRO |
| Written in | C11 and CUDA | Zig and CUDA | Rust and CUDA |
| Layers on the cards | TP4: every layer split across the four. PP4: whole layers on each. PP5: the same on five | every layer split across the four | every layer split across the four; the PRO holds the routed experts of layers 28 to 39 |
| Experts | FITQ 2.0, 2.60 bpw; PP5: DeepSeek's original weights | the same 2.60 files | DeepSeek's original weights |
| Drafter (DSpark) | DeepSeek's original weights | the recipe's fq4 version | DeepSeek's original weights |
| N-gram tables | the original ones, in memory | the recipe's packed fq6 version, in memory | the original ones, in memory |
| Context | 1,048,576 tokens, reserved for every session | 1,048,576 tokens a request, all sessions share 3,145,728 | up to 1,048,576 tokens a session |
| Sessions | TP4 4, PP4 10 (fast 9, long prompts 6), PP5 6, PP5_FITQ2 18 (long prompts 11) | 16 | 16 |

MoNaiZi-170HX splits the original weights across four cards. Four CMP 170HX of 64 GB cannot hold them, so a patch of ours puts the routed experts
of layers 28 to 39 on the PRO. Data for them crosses host memory, and the engine's recorded step graphs are off (`--no-cuda-graph`). Its figures here
carry the price of that patch. What it costs on prompts is [below the first five-card table](#first-token-of-a-cold-prompt-1).

So 16 users of TensorFold have about 196,000 tokens each when all of them are in use, or three have the full 1M. Every Anemone session
can fill its 1M at any time. The recipe's own default is 524,288 tokens a request. With it the prompts took the same time to within
7 %. Its author reports 12,444 tokens a second for a prompt of 64K tokens at 180 W; here it was 11,528 at 150 W.

## Four cards at 150 W

The best figure of a row is in bold. Fast and "long prompts" can change an answer; see [the presets](PRESETS.md#what-fast-switches).

### First token of a cold prompt

One prompt alone that the server has not seen before. Milliseconds, in brackets the prompt's tokens a second.

| Prompt tokens, ms (tok/s) | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | **43 (926)** | 55 (726) | 58 (694) | 57 (698) | 55 (726) | 75 (535) |
| 500 | 267 (1,876) | 213 (2,351) | 370 (1,352) | 371 (1,349) | 348 (1,437) | **187 (2,670)** |
| 1,000 | 461 (2,171) | 464 (2,156) | 642 (1,557) | 645 (1,551) | 610 (1,639) | **268 (3,728)** |
| 2,000 | 692 (2,889) | 662 (3,021) | 780 (2,565) | 783 (2,554) | 737 (2,713) | **381 (5,245)** |
| 2,700 | 972 (2,778) | 694 (3,892) | 1,024 (2,636) | 927 (2,914) | 849 (3,181) | **454 (5,948)** |
| 4,000 | 1,353 (2,955) | 867 (4,615) | 1,474 (2,713) | 1,251 (3,198) | 978 (4,091) | **600 (6,664)** |
| 8,000 | 1,886 (4,242) | 1,383 (5,785) | 2,196 (3,644) | 2,067 (3,870) | 1,470 (5,444) | **1,031 (7,757)** |
| 16,000 | 3,033 (5,275) | 2,372 (6,744) | 3,919 (4,083) | 3,574 (4,476) | 2,457 (6,511) | **1,859 (8,608)** |
| 32,000 | 5,447 (5,875) | 4,370 (7,323) | 7,459 (4,290) | 6,432 (4,975) | 3,622 (8,836) | **3,251 (9,842)** |
| 60,000 | 9,496 (6,319) | 7,918 (7,578) | 13,501 (4,444) | 11,467 (5,233) | 5,917 (10,140) | **5,599 (10,715)** |

With `--prefill_row_owners=1` TP4_FITQ2 reads long prompts sooner, with the same answers: 8,000 tokens in 1,732 ms (4,618 tok/s), 16,000 in 2,429 ms (6,587 tok/s), 32,000 in
3,944 ms (8,113 tok/s), 60,000 in 6,478 ms (9,262 tok/s). Short ones take longer with it ([when to use it](models/deepseek_v41_flash/SERVING.md#knob-prefill_row_owners)).

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings. The first tokens of TP4_FITQ2, with and without the PRO: v0.0.27-beta, SHA-256 `fdd7d76c…`, 1 January 2027, same commands; the usual starts have `--tp_split_least_rows=448` in place of 512.
- **TensorFold:** recipe `507a1358` on TensorFold `ccce693d`, 1,048,576 tokens a request, 16 sessions that share 3,145,728 tokens, 2.60 map. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. TensorFold ran in a container: `/model` is the 2.60 map there, `/recipe` its recipe

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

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
TF_DSV41_SESSIONS=0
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

### Writing, alone and together

"All writing" is five seconds in the middle, while everybody writes. The other rows count whole answers, from the first token of any user to the last of all. "Not served": more users than sessions, the others wait in line. Every engine writes with thinking off.

| Tokens a second, together | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One user, a story | 151.1 | **151.2** | 94.1 | 94.2 | 92.3 | 133.4 |
| One user, a C program | 370.5 | **371.1** | 234.9 | 235.3 | 230.3 | 355.9 |
| One user, an explanation in prose | 226.1 | 226.0 | 135.0 | 135.3 | 133.0 | **230.3** |
| 2 users, a story each | 229.5 | **229.7** | 168.5 | 169.5 | 160.5 | 215.4 |
| 3 users, a story each | 304.7 | **306.2** | 202.4 | 201.3 | 198.9 | 265.8 |
| 4 users, a story each | 351.2 | **351.3** | 206.1 | 205.4 | 204.1 | 304.0 |
| 5 users, a story each | not served | not served | 208.1 | 206.9 | 205.4 | **332.4** |
| 8 users, a story each | not served | not served | 252.6 | 252.6 | not served | **406.5** |
| 10 users, a story each | not served | not served | 266.9 | not served | not served | **447.1** |
| 12 users, a story each | not served | not served | not served | not served | not served | **517.9** |
| 16 users, a story each | not served | not served | not served | not served | not served | **574.1** |
| 2 users, a program each | 420.2 | **421.1** | 356.5 | 353.7 | 344.2 | 398.6 |
| 4 users, a program each | **553.2** | 552.3 | 520.1 | 503.4 | 488.8 | 463.9 |
| 4 users, a story each, all writing | **360.4** | 359.8 | 213.8 | 214.0 | 212.2 | 323.0 |
| 8 users, a story each, all writing | not served | not served | 253.5 | 255.7 | not served | **431.6** |
| 12 users, a story each, all writing | not served | not served | not served | not served | not served | **548.2** |
| 16 users, a story each, all writing | not served | not served | not served | not served | not served | **614.2** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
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

### Writing beside a long prompt

| Three users write, a cold prompt of 60K tokens arrives | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| The three together while it is read, tokens a second | 89.0 | 88.7 | 153.5 | **156.0** | 91.0 | 7.0 |
| The first token of the prompt, s (tok/s) | 16.51 (3,709) | 14.86 (4,120) | 25.02 (2,447) | 21.66 (2,828) | 9.56 (6,407) | **5.74 (10,661)** |
| The longest wait of a writer between two pieces of text, ms | 371 | 348 | **62** | 69 | 242 | 5,784 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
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

### MIA and Fraser

MIA with several users: each user / all together. Its code answer has only 48 tokens, so there the reading of the prompts counts for much. Fraser's prompt has about 2,680 tokens, the answer 2,048.

| MIA, tokens a second | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON-like text, 1 user | **418.1** | 412.9 | 251.4 | 251.7 | 246.7 | 400.0 |
| JSON-like text, 2 users | **279.6 / 536.8** | 278.8 / 535.3 | 238.7 / 469.6 | 239.5 / 471.5 | 230.5 / 454.2 | 283.7 / 533.4 |
| JSON-like text, 4 users | **197.6 / 750.3** | 197.0 / 747.9 | 156.8 / 611.5 | 157.2 / 613.3 | 151.4 / 591.6 | 161.1 / 608.1 |
| JSON-like text, 8 users | not served | not served | 83.6 / 659.5 | **83.8 / 660.9** | not served | 80.3 / 609.6 |
| Code, 1 user | **364.9** | 363.8 | 204.9 | 205.1 | 201.0 | 254.8 |
| Code, 2 users | 214.2 / 300.5 | 213.6 / 299.9 | 185.6 / 313.4 | **186.9 / 315.0** | 184.7 / 307.8 | 179.7 / 255.7 |
| Code, 4 users | 128.8 / 373.2 | 128.4 / 371.8 | 137.8 / 446.1 | **138.0 / 447.6** | 134.5 / 442.2 | 101.0 / 295.6 |
| Code, 8 users | not served | not served | **76.2 / 510.0** | 76.0 / 509.2 | not served | 54.2 / 322.1 |
| Prose, 1 user | 224.7 | 224.5 | 134.5 | 134.7 | 132.0 | **229.4** |
| Prose, 2 users | 169.5 / 327.6 | 169.2 / 326.1 | 128.3 / 253.3 | 128.6 / 253.9 | 125.5 / 247.6 | **175.4 / 337.3** |
| Prose, 4 users | 114.8 / 440.8 | 114.4 / 441.8 | 87.1 / 344.6 | 87.3 / 345.5 | 85.1 / 337.5 | **117.5 / 450.1** |
| Prose, 8 users | not served | not served | 55.2 / 438.6 | 55.4 / 439.4 | not served | **74.8 / 569.5** |

| Fraser | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokens a second, median of five | **311.8** | 307.2 | 191.7 | 188.5 | 187.0 | 287.8 |
| Lowest to highest | 299.9 to 318.2 | 302.4 to 315.8 | 186.1 to 196.0 | 181.2 to 197.5 | 184.8 to 194.3 | 274.2 to 299.2 |
| First token, ms (tok/s) | 1,056 (2,535) | 685 (3,907) | 1,096 (2,443) | 946 (2,830) | 897 (2,982) | **434 (6,168)** |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **TensorFold:** recipe `507a1358` on TensorFold `ccce693d`, 1,048,576 tokens a request, 16 sessions that share 3,145,728 tokens, 2.60 map. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. TensorFold ran in a container: `/model` is the 2.60 map there, `/recipe` its recipe

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone serve --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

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

### Quality

The loss (NLL) is measured on the original weights' own answers and texts, lower is better.

| Against the original weights' own answers | TP4_FITQ2 | TP4_FITQ2, fast | PP4_FITQ2 | PP4_FITQ2, fast | PP4_FITQ2, long prompts | TensorFold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 54 short prompts: loss (original 0.0859) | **0.1029** | 0.1031 | 0.1034 | 0.1034 | 0.1034 | 0.1030 |
| 54 short prompts: same first choice as the original, % | 97.39 | **97.40** | 97.35 | 97.35 | 97.35 | 96.90 |
| 28 long prompts: loss (original 0.2969) | 0.3603 | **0.3589** | 0.3592 | 0.3604 | 0.3604 | 0.3619 |
| 28 long prompts: same first choice as the original, % | 92.44 | **92.86** | 92.75 | 92.69 | 92.69 | 91.29 |
| 54 other long prompts: loss (original 0.3255) | 0.3892 | 0.3880 | **0.3876** | 0.3892 | 0.3892 | 0.3904 |
| 54 other long prompts: same first choice as the original, % | 92.11 | 92.28 | **92.53** | 92.19 | 92.19 | 90.79 |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **TensorFold:** recipe `507a1358` on TensorFold `ccce693d`, 1,048,576 tokens a request, 16 sessions that share 3,145,728 tokens, 2.60 map. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result. TensorFold ran in a container: `/model` is the 2.60 map there, `/recipe` its recipe

| Preset | Full server command | Profile |
| --- | --- | --- |
| `tp4_fitq2`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| `tp4_fitq2_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `pp4_fitq2`, 2.60 map | `anemone capture --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `pp4_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp4_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..25: card 0; layers 26..30: card 1; layers 31..35: card 2; layers 36..39: card 3; head: card 3; draft head: card 3" --placement=pp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |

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

## Five cards, with the RTX PRO 6000

Four CMP 170HX at 150 W and an RTX PRO 6000 limited to 400 W. MoNaiZi-170HX and Anemone's PP5 run DeepSeek's original weights, the FITQ2 starts
the 2.60 map. TensorFold's recipe is for four cards. The best figure of a row is in bold.
[PRESETS.md](PRESETS.md) has the same tables for the 3.25 bpw map.

### First token of a cold prompt

One prompt alone that the server has not seen before. Milliseconds, in brackets the prompt's tokens a second.

| Prompt tokens, ms (tok/s) | MoNaiZi-170HX | PP5, original weights | PP5, original weights, fast | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, fast | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 50 (800) | 55 (725) | 55 (726) | **43 (931)** | 55 (729) | 48 (830) | 48 (837) | 49 (822) |
| 500 | 269 (1,861) | 317 (1,577) | 316 (1,583) | 266 (1,881) | **213 (2,350)** | 294 (1,701) | 294 (1,700) | 286 (1,751) |
| 1,000 | 388 (2,580) | 526 (1,902) | 527 (1,898) | 460 (2,175) | **297 (3,367)** | 489 (2,046) | 490 (2,042) | 503 (1,989) |
| 2,000 | 573 (3,488) | 661 (3,027) | 686 (2,914) | 681 (2,937) | **463 (4,320)** | 606 (3,298) | 627 (3,190) | 613 (3,262) |
| 2,700 | 638 (4,230) | 868 (3,112) | 826 (3,270) | 964 (2,801) | **618 (4,372)** | 802 (3,367) | 768 (3,515) | 764 (3,535) |
| 4,000 | 771 (5,189) | 1,246 (3,211) | 1,251 (3,198) | 1,335 (2,997) | **674 (5,938)** | 1,124 (3,559) | 1,042 (3,837) | 957 (4,182) |
| 8,000 | 1,138 (7,028) | 2,082 (3,842) | 1,984 (4,033) | 1,866 (4,286) | **1,033 (7,745)** | 1,785 (4,481) | 1,743 (4,590) | 1,512 (5,292) |
| 16,000 | 1,941 (8,243) | 3,331 (4,804) | 3,243 (4,934) | 2,877 (5,561) | **1,894 (8,447)** | 3,071 (5,210) | 2,985 (5,361) | 2,534 (6,315) |
| 32,000 | 3,606 (8,875) | 5,933 (5,394) | 5,356 (5,975) | 4,982 (6,423) | **3,294 (9,715)** | 5,678 (5,636) | 5,128 (6,240) | 3,697 (8,655) |
| 60,000 | 6,385 (9,397) | 10,288 (5,832) | 9,075 (6,611) | 8,440 (7,109) | **5,888 (10,191)** | 10,141 (5,916) | 8,886 (6,752) | 6,010 (9,984) |

MoNaiZi-170HX with `--exact-fp8-act`, which computes the experts' inputs exactly and reads in smaller steps, took 620 ms (3,224 tok/s) for 2,000 tokens, 1,583 ms (5,054 tok/s) for 8,000 and 9,674 ms (6,202 tok/s) for 60,000 (one start). To see what our patch costs it, one start ran on the four CMP 170HX alone, with its step graphs on and experts that share memory, so its answers are wrong and only its speed counts: 480 ms (4,168 tok/s), 1,045 ms (7,652 tok/s) and 6,283 ms (9,549 tok/s).

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings. The first tokens of TP4_FITQ2, with and without the PRO: v0.0.27-beta, SHA-256 `fdd7d76c…`, 1 January 2027, same commands; the usual starts have `--tp_split_least_rows=448` in place of 512.
- **MoNaiZi-170HX:** `05327f93` with our patches (part of the experts on the PRO), DeepSeek's original weights, 16 sessions of up to 1,048,576 tokens. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. MoNaiZi-170HX ran in a container: `/model` holds DeepSeek's original files there, `/out/state` is an empty folder

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --prefix_reuse=0 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --prefix_reuse=0 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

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

### Writing, alone and together

"All writing" is five seconds in the middle, while everybody writes. The other rows count whole answers, from the first token of any user to the last of all. "Not served": more users than sessions, the others wait in line. Every engine writes with thinking off.

| Tokens a second, together | MoNaiZi-170HX | PP5, original weights | PP5, original weights, fast | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, fast | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One user, a story | 124.5 | 117.0 | 117.1 | 151.1 | **151.7** | 106.8 | 106.9 | 114.1 |
| One user, a C program | 301.5 | 257.8 | 257.8 | 371.0 | **372.1** | 255.7 | 255.8 | 260.8 |
| One user, an explanation in prose | 172.5 | 147.0 | 147.1 | 225.8 | **227.2** | 160.5 | 160.6 | 155.7 |
| 2 users, a story each | 182.8 | 206.1 | 206.0 | **230.2** | 230.1 | 198.3 | 198.4 | 194.2 |
| 3 users, a story each | 232.3 | 264.6 | 264.6 | **305.9** | 304.4 | 280.2 | 280.2 | 256.9 |
| 4 users, a story each | 270.3 | 321.8 | 321.9 | 351.2 | **351.7** | **351.7** | 348.0 | 313.4 |
| 5 users, a story each | 311.6 | 342.6 | 342.5 | not served | not served | 390.3 | **391.3** | 344.3 |
| 8 users, a story each | 368.0 | not served | not served | not served | not served | 501.4 | **502.4** | 438.3 |
| 10 users, a story each | 404.0 | not served | not served | not served | not served | **554.9** | 549.7 | 479.7 |
| 12 users, a story each | 445.2 | not served | not served | not served | not served | 609.7 | **615.7** | not served |
| 16 users, a story each | 480.8 | not served | not served | not served | not served | **675.9** | 674.3 | not served |
| 18 users, a story each | not served | not served | not served | not served | not served | 689.0 | **691.4** | not served |
| 2 users, a program each | 369.3 | 365.3 | 362.9 | 419.4 | **419.8** | 399.9 | 400.2 | 384.7 |
| 4 users, a program each | 521.5 | 615.5 | 626.5 | 552.5 | 553.7 | 706.3 | **708.5** | 606.7 |
| 4 users, a story each, all writing | 268.1 | 345.5 | 345.4 | 359.6 | 361.0 | 398.4 | **398.6** | 352.7 |
| 8 users, a story each, all writing | 389.3 | not served | not served | not served | not served | 544.7 | **544.8** | 475.0 |
| 12 users, a story each, all writing | 473.0 | not served | not served | not served | not served | **674.7** | 671.7 | not served |
| 16 users, a story each, all writing | 510.9 | not served | not served | not served | not served | 728.6 | **736.0** | not served |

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
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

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

### Writing beside a long prompt

| Three users write, a cold prompt of 60K tokens arrives | MoNaiZi-170HX | PP5, original weights | PP5, original weights, fast | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, fast | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The three together while it is read, tokens a second | 26.1 | 158.7 | 162.4 | 89.7 | 88.9 | **183.5** | 181.4 | 124.2 |
| The first token of the prompt, s (tok/s) | 14.09 (4,346) | 16.55 (3,700) | 14.73 (4,158) | 15.10 (4,057) | 12.70 (4,821) | 18.18 (3,368) | 16.03 (3,819) | **8.69 (7,048)** |
| The longest wait of a writer between two pieces of text, ms | 316 | 61 | 71 | 370 | 347 | **51** | 70 | 785 |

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
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --tp_sum_card=2 --exactness=fast /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8477 --metrics=1 --temperature=0 --top_p=1 --context_tokens=1048576 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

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

### MIA and Fraser

MIA with several users: each user / all together. Its code answer has only 48 tokens, so there the reading of the prompts counts for much. Fraser's prompt has about 2,680 tokens, the answer 2,048.

| MIA, tokens a second | MoNaiZi-170HX | PP5, original weights | PP5, original weights, fast | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, fast | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON-like text, 1 user | 336.3 | 257.2 | 255.5 | 414.1 | **414.2** | 285.4 | 284.9 | 290.5 |
| JSON-like text, 2 users | 242.9 / 465.7 | 254.2 / 499.5 | 254.4 / 499.4 | 278.7 / 534.9 | 278.6 / 535.1 | **281.6 / 553.4** | 281.2 / 552.5 | 261.1 / 514.6 |
| JSON-like text, 4 users | 201.7 / 765.0 | 218.5 / 848.1 | 219.9 / 860.4 | 196.8 / 747.5 | 197.0 / 747.8 | **248.1 / 957.5** | 247.6 / 956.4 | 208.8 / 810.8 |
| JSON-like text, 8 users | **149.5 / 1,132.2** | not served | not served | not served | not served | 140.4 / 1,099.7 | 140.6 / 1,101.6 | 134.3 / 1,053.4 |
| Code, 1 user | 295.6 | 179.6 | 179.6 | **363.6** | 363.5 | 243.0 | 242.7 | 230.3 |
| Code, 2 users | 193.0 / 288.4 | 171.6 / 291.9 | 170.1 / 289.5 | 213.4 / 300.0 | 213.5 / 299.8 | **229.2 / 382.0** | 229.1 / 380.8 | 199.8 / 338.9 |
| Code, 4 users | 178.0 / 472.0 | 146.6 / 483.7 | 146.5 / 483.8 | 128.2 / 371.5 | 128.3 / 371.5 | **205.4 / 639.7** | 204.6 / 639.5 | 160.8 / 519.6 |
| Code, 8 users | 136.9 / 693.5 | not served | not served | not served | not served | 118.6 / 779.0 | **118.5 / 779.5** | 115.5 / 743.5 |
| Prose, 1 user | 180.5 | 147.1 | 147.2 | **224.1** | **224.1** | 160.8 | 160.5 | 155.0 |
| Prose, 2 users | 138.8 / 264.2 | 133.8 / 263.9 | 133.7 / 263.4 | 169.2 / 326.2 | **169.1 / 326.3** | 158.5 / 312.2 | 158.2 / 311.8 | 138.5 / 273.6 |
| Prose, 4 users | 111.9 / 408.4 | 113.6 / 447.7 | 113.5 / 447.4 | 115.9 / 446.3 | 115.8 / 440.4 | 140.6 / 553.6 | **140.7 / 554.0** | 112.2 / 444.1 |
| Prose, 8 users | 87.6 / 598.0 | not served | not served | not served | not served | 96.3 / 759.7 | **96.4 / 761.2** | 84.5 / 669.8 |

| Fraser | MoNaiZi-170HX | PP5, original weights | PP5, original weights, fast | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, fast | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tokens a second, median of five | 212.2 | 199.4 | 205.4 | 306.9 | **312.1** | 199.8 | 202.8 | 214.2 |
| Lowest to highest | 208.5 to 224.4 | 198.3 to 207.5 | 196.1 to 207.6 | 288.0 to 318.8 | 293.5 to 317.4 | 198.2 to 208.0 | 197.8 to 206.9 | 203.3 to 217.5 |
| First token, ms (tok/s) | 631 (4,235) | 953 (2,805) | 867 (3,086) | 1,052 (2,542) | **609 (4,394)** | 859 (3,113) | 788 (3,399) | 798 (3,353) |

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The engine reads no environment variable for its settings
- **MoNaiZi-170HX:** `05327f93` with our patches (part of the experts on the PRO), DeepSeek's original weights, 16 sessions of up to 1,048,576 tokens. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. MoNaiZi-170HX ran in a container: `/model` holds DeepSeek's original files there, `/out/state` is an empty folder

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone serve --placement=pp5 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone serve --placement=pp5 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8479 --metrics=1 --temperature=1 --top_p=1 --context_tokens=1048576 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --tp_sum_card=2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone serve --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --tp_sum_card=2 --exactness=fast --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2_fast`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2_long`, 2.60 map | `anemone serve --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --model_alias=anemone --bind_address=127.0.0.1 --port=8413 --metrics=1 --temperature=1 --top_p=1 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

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

### Quality

The loss (NLL) is measured on the original weights' own answers and texts, lower is better.

| Against the original weights' own answers | MoNaiZi-170HX | PP5, original weights | PP5, original weights, fast | TP4_FITQ2 + PRO | TP4_FITQ2 + PRO, fast | PP5_FITQ2 | PP5_FITQ2, fast | PP5_FITQ2, long prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 54 short prompts: loss (original 0.0859) | **0.0918** | 0.0930 | 0.0930 | 0.1029 | 0.1031 | 0.1004 | 0.1004 | 0.1037 |
| 54 short prompts: same first choice as the original, % | not given | **98.34** | **98.34** | 97.39 | 97.40 | 97.64 | 97.64 | 97.25 |
| 28 long prompts: loss (original 0.2969) | 0.3107 | the reference | **0.3074** | 0.3603 | 0.3586 | 0.3463 | 0.3476 | 0.3598 |
| 28 long prompts: same first choice as the original, % | not given | the reference | **96.93** | 92.44 | 92.66 | 93.28 | 93.00 | 92.61 |
| 54 other long prompts: loss (original 0.3255) | **0.3384** | the reference | 0.3395 | 0.3892 | 0.3895 | 0.3764 | 0.3783 | 0.3895 |
| 54 other long prompts: same first choice as the original, % | not given | the reference | **96.38** | 92.11 | 92.15 | 92.95 | 92.59 | 92.02 |

"The reference": the original's logits of the two long sets were computed by PP5's usual start itself, and v0.0.24-beta gives them again (KL 0.000000, no other first choice). So these two sets cannot judge it, and they favour its arithmetic a little: another engine with the same weights loses something there already by rounding in another way. The logits of the 54 short prompts come from PP5 with `--numerics=exact`, so there every start is judged alike.

<details>
<summary>Setup: 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W. Full commands, profiles, environment</summary>

- **Cards:** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W
- **Host:** AMD EPYC 9J14 (96 cores), 503 GiB RAM, driver 615.71.09, CUDA 13.5.37
- **Anemone:** v0.0.24-beta, SHA-256 `be38aacd…`, 1,048,576 tokens a session when served, 32,768 for this test. Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, for four-card starts also `CUDA_VISIBLE_DEVICES=0,1,3,4`. The engine reads no environment variable for its settings
- **MoNaiZi-170HX:** `05327f93` with our patches (part of the experts on the PRO), DeepSeek's original weights, 16 sessions of up to 1,048,576 tokens. Its command and environment are below the profiles
- **Paths:** examples, the rest of a command is as it ran. `/opt/anemone/data_1214` holds `tokenizer.bin` and `original.anemone`, `fitq2` is the 2.60 map. `golden_1214` holds the original's logits, `cases.txt` the names of the texts of a set, `capture_out` takes the result. MoNaiZi-170HX ran in a container: `/model` holds DeepSeek's original files there, `/out/state` is an empty folder

| Preset | Full server command | Profile |
| --- | --- | --- |
| PP5, original weights | `anemone capture --placement=pp5 --capture_rows=6 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 1 |
| PP5, original weights, fast | `anemone capture --placement=pp5 --capture_rows=6 --wide_rows=2048 --prefill_fast_math=1 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 2 |
| `tp4_fitq2_pro`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 3 |
| `tp4_fitq2_pro_fast`, 2.60 map | `anemone capture --exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1 --pipeline_steps=1 --tp_sum_card=2 --exactness=fast --placement=tp4_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 4 |
| `pp5_fitq2`, 2.60 map | `anemone capture --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 5 |
| `pp5_fitq2_fast`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 6 |
| `pp5_fitq2_long`, 2.60 map | `anemone capture --wide_rows=2048 --prefill_fast_math=1 "--layout=vision: card 2; embedding: card 0; layers 0..4: card 0; layers 5..9: card 1; layers 10..14: card 2; layers 15..19: card 3; layers 20..21: card 0; layers 22..23: card 1; layers 24..25: card 2; layers 26..27: card 3; layers 28..39: card 4; head: card 4; draft head: card 4" --fitq2_original_from=40 --placement=pp5_fitq2 --fitq2_dir=/opt/anemone/data_1214/fitq2 --capture_golden=/opt/anemone/golden_1214 --capture_cases=/opt/anemone/cases.txt --capture_out=/opt/anemone/capture_out --context_tokens=32768 /opt/anemone/data_1214/tokenizer.bin /opt/anemone/data_1214/original.anemone` | 7 |

What each profile sets. A word of the command wins over its profile:

1. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
2. `pp5`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=7`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_block=7`, `--draft_sampled_block=5`, `--draft_policy=2`, `--draft_base_us=14430`, `--draft_tail_us=1600`, `--draft_row_us=1450`, `--draft_round_steps=2`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--decode_lane=5`, `--prefix_reuse_tokens=0`
3. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/balanced/multiple/balanced; it sets `--wide_rows=4096`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
4. `tp4_fitq2`, category/exactness/concurrency/focus = balanced/fast/multiple/balanced; it sets `--wide_rows=4096`, `--prefill_fast_math=61`, `--prefill_join_tail=3`, `--numerics=relaxed`, `--cmp_order=reference`, `--tp_wire_bf16=1`, `--rows=8`, `--full_steps=1`, `--prefill_cone=1`, `--chunks_in_flight=1`, `--pipeline_steps=1`, `--step_graphs=1`, `--exl3_tc_moe=1`, `--tp_head_mma=1`, `--tp_trunk_mma=1`, `--tp_ordered_wide=1`, `--tp_head_shards=1`, `--tp_head_stream=1`, `--tp_draft_shards=1`, `--exl3_expert_rotation=4`, `--speculative=2`, `--draft_block=5`, `--draft_positions=5`, `--draft_learned_acceptance=1`, `--draft_base_us=13000`, `--draft_tail_us=0`, `--draft_row_us=1200`, `--tp_split_least_rows=512`, `--card_memory_kept_free_mib=0`, `--batch_rows=8,8,8,12,16,24,32,48`, `--batch_verifiers=1,2,4,4,4,4,8,8`, `--batch_wide_head=1`, `--batch_draft_rows=1`, `--draft_session_acceptance=0`, `--batch_plan_ties=0`, `--exl3_tc_product_blocks=0`, `--tp_decode_round_once=0`, `--official_hc_rows=0`, `--tp_draft_layers=1`, `--tp_parallel_launch=2`, `--prefill_first=1`, `--prefill_decode_rows=1024`, `--prefill_decode_rounds=1`, `--prefill_decode_waiters=0`, `--prefill_order=3`
5. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--wide_rows=1024`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
6. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `"--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4"`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`
7. `pp5_fitq2`, category/exactness/concurrency/focus = balanced/balanced/balanced/balanced; it sets `--card_order=0,1,3,4,2`, `--rows=8`, `--prefill_cone=1`, `--step_graphs=1`, `--speculative=2`, `--draft_positions=5`, `--draft_session_acceptance=6`, `--pipeline_order=diagonal`, `--pipeline_arrival=front`, `--prefill_prompt_chunks=1`, `--prefix_reuse_tokens=0`, `--draft_probe_rounds=3`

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

## How it was measured

- One engine at a time, nothing else on the cards. Before every start of TensorFold the kit checked that the four cards were limited to 150 W and
  could reach each other.
- The clients and the texts are the same for all three, at temperature 0 with thinking off. An earlier version of this page said
  that Anemone's stories were written with thinking on. That was wrong: their texts have no thinking, and a second run that asks for thinking off in
  every request gave the same texts at the same speed. Its figures are within 2 % of those above, except four programs at once on PP4_FITQ2,
  520.1 tokens a second in the first run and 500.1 in the second.
- First tokens: three prompts a length in each of two starts, no reuse of earlier prompts (Anemone `--prefix_reuse=0`, TensorFold
  `TF_DSV41_SESSIONS=0`; MoNaiZi-170HX reported none). A figure is the mean of the two starts' medians.
- In brackets, the prompt's tokens a second are its own tokens divided by the wait for its first token. The "60K" prompt beside writers has 60,298 tokens in the first round and 62,167 in the second; its rate uses their mean.
- MIA and Fraser: one start. PP5's Fraser answer ran at 199.4 tokens a second here and at 209.2 in an earlier run; every request has another number in it,
  so the texts differ.
- Writing: two starts or more; one for "long prompts". Stories and programs have 256 tokens, explanations 400.
- Quality: Anemone's own capture. MoNaiZi-170HX gives the chance of each reference token but not its own first choice, so there is only its loss. For TensorFold one pass over each text through its API, which gives the chance of each reference token but not
  the full distribution. So there is no KL for it. At 80 of the 1,190 positions where its first choice differs, a separate greedy request at the same
  place did give the original's token. [PRESETS.md](PRESETS.md#quality-against-the-original-weights) has Anemone's.
- [BENCHMARK_COMMANDS.md](BENCHMARK_COMMANDS.md) has every Anemone command; those of the other two engines are in the setup blocks on this page.

## Credits

Special thanks to **Ash Hart** ([X](https://x.com/ashxhart), [GitHub](https://github.com/ashhart)), the author of
[TensorFold](https://github.com/ashhart/TensorFold), and to **Morrowmake** ([X](https://x.com/Morrowmake), [GitHub](https://github.com/Morrowmake)),
who made the FITQ 2.0 format, the 2.60 map and the recipe and patches that run it on TensorFold. This comparison exists because both
publish their work, and Anemone's own FITQ kernels follow designs of theirs. Special thanks to **Zack** ([@ZackO2o](https://github.com/ZackO2o)) too, the author of
[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX). The ideas behind Anemone's fast come from there. MIA's benchmark is by
[MiaAI-Lab](https://github.com/MiaAI-Lab). The model is by [DeepSeek](https://huggingface.co/deepseek-ai).
Everybody else is in [CREDITS.md](CREDITS.md).
