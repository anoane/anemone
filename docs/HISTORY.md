<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Earlier measurements of Anemone

The [README](../README.md#measured-performance-and-limits) gives the current results.
Here each comparison appears under the newer release. Read the commands, defaults and limits as they stood on
the date of the test. The two DeepSeek-V4.1-Flash checkpoints have different weights and different golden answers.
A session of 1M reserves 1,048,576 tokens. Only a fill test says how long a prompt of that size took.

- [v0.0.24 and v0.0.23 on 1214](#v0024-beta-and-v0023-beta)
- [Session counts from v0.0.19 and earlier](#v0019-beta-and-earlier-session-counts)
- [v0.0.18 and v0.0.17 on 1214](#v0018-beta-and-v0017-beta)
- [v0.0.15 and v0.0.14 on 1214](#v0015-beta-and-v0014-beta)
- [v0.0.13 on 1017](#v0013-beta)
- [v0.0.12 on 1017](#v0012-beta)
- [v0.0.11 and v0.0.10 on 1017, including the engine comparisons](#v0011-beta-and-v0010-beta)
- [Earlier builds on 1017](#earlier-builds-on-1017)
- [Weights and profiles used in these tests](#weights-and-profiles)

## v0.0.24-beta and v0.0.23-beta

### PP5 and the map splits on checkpoint 1214

These two tables belong together. The first pairs the two releases. The second distinguishes the original
four-card 3.25 start from the one with `--concurrency=multiple`. The current [preset tables](PRESETS.md)
use the latter and a separate client for the ten prompt lengths.

**Prompts on TP4_FITQ2 gain most** (tok/s, v0.0.23-beta in brackets). A cold prompt of 60K tokens with the 2.60 map is
read at 6,169 (5,310) on the four CMP cards, at 6,949 with an RTX PRO 6000 beside them and the same answers, and at
10,052 with `--exactness=fast` as well, which changes answers a little
([USAGE.md](USAGE.md#four-cmp-170hx-and-an-rtx-pro-6000-the-fastest-start)). 2K tokens: 2,444 (2,433), 2,450 and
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
the FITQ 2.0 folders is in the release notes ([2.60](../RELEASE_NOTES.md#new-in-v0021-beta),
[3.25](../RELEASE_NOTES.md#new-in-v0022-beta)).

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
| That prompt's first token | 16.62 s, 3,685 tok/s (16.63 s, 3,682 tok/s) | 18.18 s, 3,368 tok/s (18.12 s, 3,380 tok/s) | 17.52 s, 3,495 tok/s (17.56 s, 3,487 tok/s) | 25.02 s, 2,448 tok/s (25.04 s, 2,446 tok/s) | one user: 15.27 s, 4,010 tok/s (15.25 s, 4,016 tok/s) | 16.51 s, 3,709 tok/s (16.92 s, 3,619 tok/s) | not served | one user: 20.63 s, 2,968 tok/s (20.64 s, 2,967 tok/s) |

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
| That prompt's first token, s (prompt tok/s) | 16.51 (3,709) | 14.86 (4,121) | 15.09 (4,058) | 12.70 (4,822) | not served | not served | not served | not served | not served |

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

### Session counts reported with the comparison

The FITQ 2.0 counts below came from the startup fit on 30 December 2026. The 2.60 map with
`--fitq2_original_from=40` was an additional test.

| Profile and placement | Sessions at 1M (default) |
| --- | ---: |
| FITQ 2.0, `--placement=pp5_fitq2`, the 2.60 bpw folder of 1214 (R&D, opt-in, lossy) | 18 (22 with `--fitq2_original_from=40`) |
| FITQ 2.0, `--placement=pp5_fitq2`, the 3.25 bpw folder of 1214 (R&D, opt-in, lossy) | 16 |
| FITQ 2.0, `--placement=pp4_fitq2` (four CMP cards, no PRO), the 2.60 bpw folder of 1214 (R&D, opt-in, lossy) | 10 |
| FITQ 2.0, `--placement=pp4_fitq2`, the 3.25 bpw folder of 1214 (R&D, opt-in, lossy) | 2 |
| FITQ 2.0, `--placement=tp4_fitq2`, the 2.60 bpw folder of 1214 (R&D, opt-in, lossy) | 4 (on BATCH, chosen at startup) |
| FITQ 2.0, `--placement=tp4_fitq2`, the 3.25 bpw folder of 1214 (R&D, opt-in, lossy) | 1: for several users take PP5_FITQ2 |

### Image inputs in the v0.0.24-beta README

The limit was 256 images per request. The estimate of about 10.8 MB of host RAM per
image was for the patches. The claim of no extra card memory or session cost applies to PP5.
The option `--image_download=0` disables URL downloads.
See the [image limits](USAGE.md#62-chat-completions-and-streaming) for the other placements.

## v0.0.19-beta and earlier session counts

The following rows retain the dates, maps and qualifications of the original session table. The original weights on
PP5 were checked on 1017 and again on 1214. The 2.9 bpw EXL3 result of 24 December used 1214.
The FITQ 2.0 counts appear in the preceding section.
TP4_PRO, A4NX and the 2.68 bpw EXL3 map here used 1017. The exact profile has its own smaller context limit.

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
| FITQ, `--placement=tp4_fitq`, the published 1017 model or the v3 map (R&D, opt-in, lossy) | 1 (v0.0.13-beta, at the fit ladder's `--wide_rows=512`) |
| EXL3, TP4, 2.68 bpw map (opt-in, no quality claim yet) | 2 (memory fit of 16 Nov; 2 x 1M is unmeasured: see the Limits) |
| Original exact | 1 session of 512 tokens (bounded recipe) |

Measured with the startup fit of a plain default serve of each placement on the reference machine, with no other engine
on the cards: the placement, the tables, the pack or map and its verified copies, and no other option. PP5 was measured
on 17 Nov 2026 (v0.0.4-alpha) and again on 24 Dec 2026 (v0.0.19-beta, 6; 14 with `--exactness=fast`), TP4_PRO on
30 Nov 2026 (v0.0.9-beta), EXL3 on 24 Dec 2026 (v0.0.19-beta, checkpoint 1214's map), TP4_A4NX on 14 Dec 2026 (v0.0.13-beta; 4 from v0.0.10-beta to v0.0.12-beta), the 2.68 bpw map
on 16 Nov 2026 (v0.0.3-alpha), and on R&D builds of v0.0.11-beta's development line on 5-6 Dec 2026 the 3.0 bpw map and
PP5_A4NX (the 2.2 bpw checkpoint's maps, [USAGE.md](USAGE.md)); TP4_FITQ on the v3 map and the published model on
14 Dec 2026 (v0.0.13-beta): at 1M the default 2,048 wide rows leave ranks 1 and 3 short by 2,178 MiB (their expert
blocks are the intermediate split's larger shares), so the fit ladder ran the serve again at `--wide_rows=512` and
printed the rung (v0.0.12-beta refused the start, naming the context it does not shrink).
Since v0.0.15-beta the ladder
first levels the cards (`--exl3_expert_rotation=3`), which holds 2,048 rows on both 1214 maps (20 Dec 2026); the 1017 maps
were not started again. Since v0.0.17-beta a map's layer scales are held once a layer, and the plain default start on
both 1214 maps holds 2 sessions of 1M at 1,024 rows (22 Dec 2026). TP4_PRO's memory holds 2
sessions of 1M, but 2 x 1M
tokens fault on the first request ([RELEASE_NOTES.md](../RELEASE_NOTES.md)'s Limits), so its fit holds at most 6 sessions
and 1.5M session tokens, the plans that served with every slot busy, and the start prints `session slots: max -> 1 of
1048576 tokens each`; a start whose first card keeps under 1280 MiB after the arenas is refused. For PP5 that is
`serve --placement=pp5` with the tables and the pack only: the default resolver applies the PP5 base recipe itself, and
the start prints `session slots: max -> 6 of 1048576 tokens each` (5 on v0.0.3-alpha).

- **1M tokens for every session.** Each session gets the full 1,048,576-token context by default, and the startup
  fit serves as many sessions as the cards hold ([above](#v0019-beta-and-earlier-session-counts)). PP5's lossy fast tier
  (`--exactness=fast`) keeps the attention pools as the reference's FP4 records and fits 14 sessions of 1M where the
  default fits 6.

The benchmark recipes in
[SERVER_PROFILES.md](models/deepseek_v41_flash/SERVER_PROFILES.md) pin 65,536 tokens × 8 sessions for the comparison runs: drop those two
options to serve 1M sessions. More memory per card fits more sessions.

To trade context for sessions by hand:
- `--context_tokens=N`: the context of every session, a multiple of 16, at least 16,384 on TP placements. For
  example, PP5's default start with `--session_slots=max` holds 54 sessions at `--context_tokens=65536` (v0.0.17-beta 32).
- `--session_slots=N`: a fixed count. A count the cards cannot hold is refused before the load, with the most that
  fit.

See [SERVER_PROFILES.md](models/deepseek_v41_flash/SERVER_PROFILES.md#memory-slots-context-and-1m) for the memory options.

## v0.0.18-beta and v0.0.17-beta

### Checkpoint 1214 on the reference machine

The v0.0.18-beta release ran on 23 December 2026. The v0.0.17-beta release check was on 22 December.
v0.0.19-beta and v0.0.20-beta were not benchmarked (single comparisons: [RELEASE_NOTES.md](../RELEASE_NOTES.md#changed-defaults)). Anemone v0.0.18-beta's release executable
served the three 1214 recipes ([DeepSeek-V4.1-Flash-1214-anemone-pp5](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-anemone-pp5), [DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-hybrid-3.0bpw), [DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq-k3-3.0bpw)).
The separate [quality comparison](#quality-on-checkpoint-1214) uses earlier releases.

**Speed.** One client for each setup (the MIA and Fraser benches of Anemone's serving baseline), streamed, every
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
| 1M fill (1,046,528 tokens): first token | 221.7 s, 4,720 tok/s (232.4 s, 4,503 tok/s) |
| Decode after the 1M fill (tok/s) | 108.9 (105.5) |
| Four 1M prompts at once: prefill together; then one stream's decode, mean of the four (tok/s) | 4,728; 75.7 (4,505; 75.2 in v0.0.17-beta's release check, 22 December) |
| Fraser at 512K, 10 random nonces: decode, median (tok/s) | 204.2 (202.1) |
| One decoder beside a cold 54K prompt, default start (tok/s); the prompt (tok/s) | 61.8; 5,003 (65.0; 4,695) |

On checkpoint 1017 one stream decodes 247.9 / 190.6 / 129.6 tok/s (v0.0.12-beta, below) at 4.96 / 3.70 / 2.04 accepted
tokens a step; on 1214 v0.0.18-beta decodes 252.3 / 175.9 / 144.8 tok/s at 5.33 / 3.64 / 2.05, with a draft of seven
positions: 47 / 48 / 71 steps a second, against 50 / 52 / 64 on 1017.

For the 2.9 bpw map of checkpoint 1214, TP4_EXL3 with `--exl3_expert_rotation=3` reached 96.31 % top-1
agreement with 1214's own reference. The capture used v0.0.18-beta. Rotation 3 became the default in
v0.0.19-beta. The [1017 scores](#earlier-builds-on-1017) used rotation 0.

## v0.0.15-beta and v0.0.14-beta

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

### Comparison with the sm80 fork on 1214

The comparison published on 16 December 2026 used Anemone v0.0.14-beta.
Every setup ran on the reference machine: PP5 on 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W + 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W; TP4_FITQ and the vLLM sm80 fork on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W
(the RTX PRO 6000 not used).
[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) `81c22b9`, a vLLM sm80 fork serving the original 1214 weights, was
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

## v0.0.13-beta

### Checkpoint 1017 and the published FITQ map

- **FITQ on the four CMPs, with Anemone's own model.** GPU split TP4_FITQ (`--placement=tp4_fitq`, R&D, opt-in, lossy)
  serves FITQ 1.0 maps with the tensor-core MoE, among them the published model
  [anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw),
  the in-tree encoder's map at exactly the byte budget of the public v3 map. One session of the full 1M now fits (the
  fit ladder's 512 wide rows): a 1,046,556-token prompt is answered first in **367.5 s**, then decoded at **114.2
  tok/s** (v0.0.12-beta's own fit was one session of 512K). One structured stream decodes at **384.5 tok/s** (383.2).
  On the v3 weights against vLLM 0.35.0 on the same cards, Anemone leads at one stream (**385.0** / 296.1 / 204.3 tok/s
  against 364.4 / 279.6 / 179.2), on the 1M first token (**366.6 s**, 2,855 tok/s, against 696.9 s, 1,502) and on decode after it (**105.5
  tok/s** against 50.1); vLLM leads at four and eight streams and on the 50K prefill (4,276 against 2,870 tok/s)
  ([the comparison](#tp4_fitq-on-v0013-beta)). Against v3 at equal bytes the published model has the lower KL on the
  public golden corpus (0.027879 against 0.029063, its 95 % interval just reaching zero; NLL and top-1 agreement at
  noise) and on the fresh92 held-out half that chose it among the cycle's candidates, measured with the encoder's own
  forward (0.033447 against 0.044179), and the higher KL on the engine's dev set (0.05750 against 0.05579); its decode
  kernels against TensorFold are in
  [FITQ_STATUS.md](models/deepseek_v41_flash/results/FITQ_STATUS.md).

### TP4_FITQ on v0.0.13-beta

Measured on 14 December 2026 on build 3f8b7ac0, its kernel code the release's, and in brackets on v0.0.12-beta's release
executable (1cdf50c6) in the same lease, on the reference machine, the CMPs at 150 W, through the same client, prompts
and settings (T=0, thinking off): MIA's structured, code and prose answers at one, four and eight streams (three runs),
a 50K-token cold prefill (the median of three), a generator decoding alone, and a fixed 1,046,556-token prompt's first
token and the 256-token decode after it (one run each: these rows vary by up to about 20 % between runs). Four
identity prompts give v0.0.12-beta's texts at T=0 and at seeded T=1. The full tables and their method are in
[RELEASE_NOTES.md](../RELEASE_NOTES.md#measured).

TP4_FITQ: the published model and the v3 map, each at its default static 1M fit (one session, 512 wide rows), with
v0.0.12-beta's executable at its own fit (one session of 524,288 tokens, `--wide_rows=1024`) in brackets; the last
column is vLLM on the v3 weights and the same four CMPs ([SERVING.md](models/deepseek_v41_flash/SERVING.md#53b-tp4_fitq-a-fitq-map-rd);
PRO excluded):

Hardware: 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W, for Anemone and for vLLM (the RTX PRO 6000 not used).

| TP4_FITQ, 1 session of 1M | Anemone, the published model | Anemone, v3 | vLLM 0.35.0, v3 weights, 1M (12-13 Dec 2026) |
| --- | ---: | ---: | ---: |
| One stream, structured / code / prose (tok/s) | 384.5 / 296.3 / 196.0 (383.2 / 297.0 / 196.1) | 385.0 / 296.1 / 204.3 (384.1 / 296.4 / 204.0) | 364.4 / 279.6 / 179.2 |
| One stream, first token, structured / code / prose (ms) | 12 / 15 / 15 (12 / 15 / 14) | 12 / 15 / 15 (12 / 15 / 15) | 128 / 108 / 111 |
| Four streams sent at once (Anemone: its 1 session serves them one after the other; vLLM: in parallel): structured / code / prose (tok/s) | 380.5 / 275.8 / 194.9 (379.5 / 275.1 / 194.5) | 381.1 / 275.7 / 203.1 (380.3 / 275.5 / 202.7) | 671.9 / 300.8 / 357.5 |
| Eight streams sent at once (Anemone: one after the other; vLLM: in parallel): structured / code / prose (tok/s) | 380.1 / 276.2 / 194.9 (379.4 / 276.9 / 194.7) | 380.4 / 275.5 / 203.0 (379.7 / 275.6 / 202.6) | 678.3 / 347.8 / 336.3 |
| 50K cold prefill (tok/s) | 2,863 (3,359) | 2,870 (3,360) | 4,276 |
| 1M fill (1,046,556 tokens): first token | 367.5 s, 2,848 tok/s (151.3 s, 3,452 tok/s at 522,240 tokens) | 366.6 s, 2,855 tok/s (151.2 s, 3,454 tok/s at 522,240 tokens) | 696.9 s, 1,502 tok/s |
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
- Anemone leads on the 1M fill's first token (366.6 s, 2,855 tok/s, against 696.9 s, 1,502 tok/s) and the decode after it (105.5 against 50.1
  tok/s).
- vLLM leads at four streams in all, 671.9 / 300.8 / 357.5 against 381.1 / 275.7 / 203.1 tok/s, and at eight, 678.3 /
  347.8 / 336.3 against 380.4 / 275.5 / 203.0. The cause: Anemone holds one 1M session, so the other streams queue,
  while vLLM's paged pool shares its tokens among four sequences.
- vLLM leads on the 50K cold prefill: 4,276 against 2,870 tok/s. The cause: the 1M fit leaves room for 512 wide rows.

A one-session column has no generator-during-a-read figure: its reader waits for the generator to finish. On every
multi-session split a decode stream slows next to a concurrent long prefill, as on v0.0.12-beta
([RELEASE_NOTES.md](../RELEASE_NOTES.md#limits)); v0.0.15-beta keeps decoding
beside it ([RELEASE_NOTES.md](../RELEASE_NOTES.md#faster-in-v0015-beta)). vLLM:
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v4 (e024db92: vLLM 0.35.0 with the CMP
kernels of kprinssu/vllm-170hx), TP4 over the four CMPs at 1,048,576 tokens (TP must divide the 64 heads, so the PRO
stays idle), its serve flags with 4 sequences and DSpark 5, the KV offload lowered from its 32 GiB to 16 GiB (this
host's /dev/shm), measured on 12-13 December 2026 with the same client and not measured again.

The [release check](../RELEASE_NOTES.md#release-check) on checkpoint 1017 covered PP5, TP4_PRO, TP4_EXL3,
TP4_A4NX, PP5_A4NX and TP4_FITQ. The [validation record](VALIDATION.md) covers v0.0.14-beta through
v0.0.24-beta on checkpoint 1214.

## v0.0.12-beta

Checkpoint 1017 on PP5 used the four CMP cards and one RTX PRO 6000 Blackwell.
The strict cold prefill and the fast tier in the following account are from the two earlier versions named there.

- **Mining cards plus one workstation card.** The original FP8/FP4 weights run as a five-stage pipeline over four CMP
  170HX and one RTX PRO 6000 Blackwell, with native Blackwell arithmetic on the PRO. On v0.0.11-beta (8 December
  2026) its strict cold prefill was **3,992 tok/s**, the fastest in the v0.0.11-beta comparison below (v0.0.10-beta 4,006.0; the
  CMPs at 150 W). EXL3 runs on the four CMP 170HX alone. With production's settings (6 sessions of 1M), v0.0.12-beta's
  release executable answers a fresh 1,046,559-token prompt first in **284.7 s** (about 3,676 tok/s) and then decodes at
  **85.4 tok/s** (v0.0.11-beta 284.9 s and 88.0 tok/s; single runs, up to about 20 % apart between runs); on
  v0.0.10-beta the lossy fast tier with `--focus=prefill` prefilled a 1M prompt at **6,558 tok/s**
  ([RELEASE_NOTES.md](../RELEASE_NOTES.md#measured-1)).

### v0.0.12-beta against v0.0.11-beta

v0.0.12-beta's release executable (SHA-256 prefix 1cdf50c6) and, in brackets, v0.0.11-beta's (162a65ea) on the reference
machine on 12 December 2026, the CMPs at 150 W, each executable in its own lease, through the same client, prompts and
settings (T=0, thinking off): MIA's structured, code and prose answers at one, four and eight streams, a 50K-token cold
prefill (the median of three) and decode after a filled context (256 tokens, one run on a prompt with a fresh nonce:
these rows vary by up to about 20 % between runs). Every MIA text is identical between the two executables, 33 of 33 on
each split. The full tables and their method are in [RELEASE_NOTES.md](../RELEASE_NOTES.md#measured-1).

| Original PP5, 6 sessions of 1M (the default) | v0.0.12-beta (v0.0.11-beta) |
| --- | ---: |
| One stream, structured / code / prose (tok/s) | 247.9 / 190.6 / 129.6 (248.4 / 191.0 / 129.7) |
| Four streams, all: structured / code / prose (tok/s) | 798.9 / 499.9 / 422.5 (801.6 / 500.6 / 424.5) |
| Eight streams, all: structured / code / prose (tok/s) | 679.5 / 417.9 / 362.9 (682.1 / 453.0 / 364.4) |
| 50K cold prefill (tok/s) | 4,315 (4,326) |
| Decode after 129K / 522K / 1M filled (tok/s) | 88.6 / 93.6 / 85.4 (84.3 / 92.0 / 88.0) |

The eight-stream code runs last under a second each: their three runs gave 370.5, 452.4 and 417.9 tok/s in all
(v0.0.11-beta 370.0, 453.0 and 453.2).

## v0.0.11-beta and v0.0.10-beta

### Checkpoint 1017 on the four CMP cards and on PP5

The A4NX session counts in the first paragraph include the change in v0.0.13-beta. The 2.9 bpw comparator is
TP4_EXL3. The 2.2 bpw A4NX golden capture used FP16 operands on 1 December, and the 3.0 bpw delta pack
was tested during development of v0.0.11-beta.

- **Five 1M sessions on the four CMPs.** GPU split TP4_A4NX (`--placement=tp4_a4nx`, opt-in) serves the 2.2 bpw A4NX map
  of DeepSeek-V4.1-Flash-1017 with TP4_EXL3's engine: 5 sessions of 1M (v0.0.12-beta 4) where the 2.9 bpw map fits two (one
  up to v0.0.18), on BATCH (on v0.0.10-beta's pre-fix executable four 1M prompts prefilled together at
  **3,808 tok/s** and decoded at **243.7 tok/s** in all). On
  the comparison's commands (65,536 tokens x 8 sessions) its donor decode on v0.0.11-beta was **383.3 tok/s**
  at one structured stream and **1,030.5 tok/s** at eight, the fastest in the comparison (v0.0.10-beta 375.6 and
  995.0). It trades quality for that: 93.89 % top-1 agreement with the exact reference on the golden
  corpus, against 96.20 % for the 2.9 bpw map. It also serves hybrid A4NX maps, among them the 3.0 bpw delta pack
  (96.58 %).
- **PP5 over an A4NX map.** GPU split PP5_A4NX (`--placement=pp5_a4nx`, opt-in, lossy) keeps the PRO's layers
  original and runs the CMPs' layers in A4NX: on R&D builds, 11 sessions of 1M on the 2.2 bpw checkpoint's balanced
  map, 22 on its capacity map ([USAGE.md](USAGE.md)).
- **Exact top-k at full speed.** Sampling with top_k finds its cutoff in one pass, with the same tokens as the former
  64-pass bisection: on a v0.0.11-beta R&D build, T=1 with top_k=20 decoded at **122.0 tok/s** on TP4_EXL3 (91.1 with
  the bisection), **121.8** on TP4_A4NX (86.5) and **90.3** on PP5 (67.6), the top_k=0 rate
  ([RELEASE_NOTES.md](../RELEASE_NOTES.md#v0011-beta)).

The sampling test ran on 7 December 2026 with seed 1234 on each balanced serve. The one-pass setting was
`--sampler_top_k_single=1` and the bisection setting was `--sampler_top_k_single=0`.

### v0.0.11-beta measurements

Anemone v0.0.11-beta measured on 857e4e81 (source `283fcb7b`), whose hot path is text-identical to the release
executable 162a65ea, on 8 December 2026, with v0.0.10-beta's values in brackets (its pre-fix executable, SHA-256 prefix
abdc7836, on 3 December 2026; the PP5 column on 2 December), with the documented balanced commands
([SERVER_PROFILE_COMMANDS.json](models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json): EXL3 balanced on the 2.9
bpw map, TP4_A4NX balanced on the A4NX map, original PP5 balanced) and the 5-6 November protocols, the CMP cards at
their 150 W limit (the November runs set them to 180 W); v0.0.10-beta's bracketed values are the matrix's
[V13](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v13-v0010-beta-on-the-release-branchs-earlier-and-pre-fix-executables-pp5-at-1m-pp5s-fast-tier-tp4_a4nx-and-tp4_exl3-batching-2-3-dec-2026).
On these commands (65,536 tokens x 8 sessions) TP4_EXL3 runs BATCH by its command's knobs (with the turns prefill order,
`--prefill_order=0`) and TP4_A4NX chooses it at startup. Donor decode permits prefix reuse. Conditional-head quality
covers all 435 cases and 66,409 positions (18 Nov 2026; TP4_A4NX's 1 Dec 2026 with FP16 operands, and its paired rows
with its default I8X2 operands, on an R&D build of the same kernels), with exact quality reported as reference
self-comparison; Original exact's C1 decode is the 6 November measurement. Protocols and qualification limits are in the
[full matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md),
[benchmark methods](models/deepseek_v41_flash/results/BENCHMARKS.md) and
[golden metrics](models/deepseek_v41_flash/results/GOLDEN_METRICS.md).

| Measurement | TP4 EXL3 balanced | TP4_A4NX balanced | Original PP5 balanced | Original exact |
| --- | ---: | ---: | ---: | ---: |
| C1 structured donor decode (tok/s) | 316.6 (315.5) | 383.3 (375.6) | 247.6 (247.6) | 7.8 (6 November 2026) |
| C8 structured aggregate donor decode (tok/s) | 869.2 (865.9) | 1,030.5 (995.0) | 805.9 (806.2) | outside one-session, capacity 512 scope |
| Strict cold prefill, nine cached=0 requests (tok/s) | 3,159 (3166.0) | 3,713 (3713.0) | 3,992 (4006.0) | outside one-session, capacity 512 scope |
| Paired conditional-head top1 agreement | 7627/7878 (96.81%) | 7430/7878 (94.31%) | 7737/7878 (98.21%) | 7878/7878 (100.00%) |
| Paired conditional-head perplexity | 1.121 | 1.172 | 1.096 | 1.083 |

### Engine comparison

A compact view of the configurations recorded in the [full matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md).
Original PP5 uses native PRO arithmetic; outputs depend on assigned layers.

| Property | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | --- | --- | --- | --- | --- | --- |
| Runtime | C11/CUDA | C11/CUDA | C11/CUDA | vLLM | vLLM | vLLM |
| GPUs | 4 × CMP 170HX | 4 × CMP 170HX | 4 × CMP 170HX + RTX PRO 6000 Blackwell | 4 × CMP 170HX | 4 × CMP 170HX | 4 × CMP 170HX |
| Placement | TP4 | TP4 | Layer PP5 | TP4 | TP4 | TP4; PP4 option |
| Routed weights | EXL3 hybrid | A4NX 2.2 bpw (EXL3 bytes, A4NX codebook) | Original FP8/FP4 | EXL3 hybrid | EXL3 hybrid | EXL3 hybrid |
| State/KV storage | FP16 carriers | FP16 carriers | FP16 carriers | BF16 | BF16 | FP8 + BF16 RoPE |
| Drafting | DSpark | DSpark | DSpark | DSpark | DSpark | DSpark |

### Benchmark comparison

Anemone's columns are v0.0.11-beta measured on 857e4e81 (source `283fcb7b`), whose hot path is text-identical to the
release executable 162a65ea, on **8 December 2026**, v0.0.10-beta's in brackets (its pre-fix executable on 3 December
2026, PP5's on 2 December, as above), on the documented balanced commands and the
5-6 November protocols ([C1/C8 donor decode](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v1-11-donor-decode-gnmacs-pinned-client-180-w-aggregate-toks-c1-per-stream)
with prefix reuse allowed, [cold prefill](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v2-prefill), the
matrix's [V13](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v13-v0010-beta-on-the-release-branchs-earlier-and-pre-fix-executables-pp5-at-1m-pp5s-fast-tier-tp4_a4nx-and-tp4_exl3-batching-2-3-dec-2026)),
with the CMP cards at their 150 W limit; the 6 November Anemone runs set the CMPs to 180 W, and the peers' power is in
the full matrix. TP4_A4NX runs the 2.2 bpw A4NX map, lossy against the 2.9 bpw map of the EXL3 column.
Peer values retain their recorded dates and recipes; Curtis uses the speed lane.
Power settings and sample counts are recorded in the full matrix. These are point estimates.

Anemone's [startup times (A11)](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#a-identity-provenance-packaging)
run from a fresh process to serving readiness, with model files and optional NVMe
replicas already prepared. Anemone excludes the one-time NVMe replica creation/copy;
OS/storage caches were not cleared. Peer measurements retain their process/container
boundaries and startup gates. [Fraser C1 TTFT](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v3-fraser-27k-prompt-thinking-off-2048-token-cap-t0)
measures time to first token for the 2.7K-token prompt. Its rate is one user's 2,644 prompt tokens divided by that time.

| Metric | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Donor C1 structured (tok/s) | 316.6 (315.5) | 383.3 (375.6) | 247.6 (247.6) | 291.4 | 312.5 | 355.8 |
| Donor C1 code (tok/s) | 227.9 (227.5) | 281.7 (276.3) | 190.6 (190.6) | 212.3 | 245.5 | 259.8 |
| Donor C1 prose (tok/s) | 159.5 (160.8) | 199.5 (196.5) | 129.6 (129.6) | 150.9 | 164.2 | 193.6 |
| Donor C8 structured, aggregate (tok/s) | 869.2 (865.9) | 1,030.5 (995.0) | 805.9 (806.2) | 806.8 | 779.8 | 886.3 |
| Donor C8 code, aggregate (tok/s) | 604.7 (598.1) | 770.2 (739.0) | 547.2 (547.4) | 475.0 | 436.0 | 609.3 |
| Donor C8 prose, aggregate (tok/s) | 466.2 (468.6) | 618.3 (592.7) | 422.3 (422.5) | 348.6 | 433.7 | 448.4 |
| Strict cold prefill, nine requests (tok/s) | 3,159 (3166.0) | 3,713 (3713.0) | 3,992 (4006.0) | 1746.0 | 3807.0 | 2343.0 |
| Fraser C1 TTFT | 1,615 ms, 1,637 tok/s (1622.2 ms, 1,630 tok/s) | 1,413 ms, 1,871 tok/s (1426.0 ms, 1,854 tok/s) | 1,494 ms, 1,770 tok/s (1502.8 ms, 1,759 tok/s) | 1518.0 ms, 1,742 tok/s | 857.0 ms, 3,085 tok/s | 1118.0 ms, 2,365 tok/s |
| Prepared-model start to serving (s; Anemone replica copy excluded) | 31.4 (31.4) | 47.5 (46.5; the A4NX map read from one NVMe copy, no replica; includes the BATCH rerun) | 19.2 (19.2) | 499.0 | ~210–420 | ~205 |

### Fraser comparison

[Fraser protocol](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v3-fraser-27k-prompt-thinking-off-2048-token-cap-t0):
2.7K-token prompt, thinking off, 2,048-token output cap and T=0. Anemone uses v0.0.11-beta measured on
857e4e81 (source `283fcb7b`), whose hot path is text-identical to the release executable 162a65ea, on **8 December
2026**, v0.0.10-beta's in brackets (its pre-fix executable on 3 December 2026,
PP5's column on 2 December, as above), with the documented balanced commands, the CMP cards at 150 W
(the 6 November Anemone runs: 180 W); peer measurements retain their recorded dates, recipes and power. Curtis uses the
speed lane. C1, C4 and C8 mean one, four and eight concurrent users. Values are medians; end-to-end aggregate rates
include time to first token (TTFT). Beside the TTFT is one user's 2,644 prompt tokens divided by it. Original PP5 uses native PRO arithmetic, so outputs depend on assigned layers.

| Metric | Anemone EXL3 balanced | Anemone TP4_A4NX balanced | Anemone original PP5 weights balanced | Curtis | Morrow | GNmac |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 per-stream decode (tok/s) | 232.9 (228.9) | 278.1 (267.9) | 179.5 (175.1) | 214.1 | 231.8 | 253.8 |
| C1 end-to-end aggregate (tok/s) | 195.9 (192.8) | 232.2 (224.6) | 158.1 (154.5) | 183.9 | 210.2 | 221.6 |
| C1 TTFT | 1,615 ms, 1,637 tok/s (1622.2 ms, 1,630 tok/s) | 1,413 ms, 1,871 tok/s (1426.0 ms, 1,854 tok/s) | 1,494 ms, 1,770 tok/s (1502.8 ms, 1,759 tok/s) | 1518.0 ms, 1,742 tok/s | 857.0 ms, 3,085 tok/s | 1118.0 ms, 2,365 tok/s |
| C4 per-stream decode (tok/s) | 100.9 (100.8) | 129.4 (126.4) | 147.9 (146.7) | 74.2 | 94.6 | 103.0 |
| C4 end-to-end aggregate (tok/s) | 301.1 (303.4) | 377.9 (373.1) | 431.2 (435.4) | 258.6 | 316.2 | 339.8 |
| C4 TTFT | 6,332 ms, 418 tok/s (6368.8 ms, 415 tok/s) | 5,533 ms, 478 tok/s (5554.9 ms, 476 tok/s) | 4,506 ms, 587 tok/s (4540.6 ms, 582 tok/s) | 4610.0 ms, 574 tok/s | 3547.0 ms, 745 tok/s | 3450.0 ms, 766 tok/s |
| C8 per-stream decode (tok/s) | 64.1 (64.0) | 82.8 (80.5) | 74.5 (74.5) | 55.5 | 55.2 | 63.1 |
| C8 end-to-end aggregate (tok/s) | 363.2 (362.5) | 452.3 (438.1) | 462.6 (453.7) | 361.9 | 361.9 | 421.1 |
| C8 TTFT | 12,623 ms, 209 tok/s (12631.7 ms, 209 tok/s) | 11,058 ms, 239 tok/s (11105.8 ms, 238 tok/s) | 7,477 ms, 354 tok/s (7512.1 ms, 352 tok/s) | 6993.0 ms, 378 tok/s | 6825.0 ms, 387 tok/s | 5081.0 ms, 520 tok/s |

## Earlier builds on 1017

### v0.0.9-beta and v0.0.4-alpha

The [session table](#v0019-beta-and-earlier-session-counts) records the TP4_PRO limit on 30 November and
the PP5 change on 17 November. The 18 November 2026 full golden run used v0.0.4-alpha. The A4NX result
was added on 1 December. The comparison with 1214 below uses that checkpoint's own reference.

- **Exactness by choice.** The exact profile reproduces the pinned original serial reference: over 263 positions all
  34,000,640 full-vocabulary F32 logits match (XR57, the exact recipe's qualification,
  [original_reference_serial_m1](../tools/models/deepseek_v41_flash/cli/AXES.md#original_reference_serial_m1)). It is the reference the golden
  scores compare against: over all 435 golden cases (66,409 positions) the default routes reach 98.01 % (PP5),
  98.01 % (TP4_PRO), 96.20 % (TP4_EXL3 with `--exl3_expert_rotation=0`, its default up to v0.0.18; with the new default, on checkpoint 1214 against its own reference, 96.31 %) and 93.89 % (the A4NX map) top-1 agreement with it ([GOLDEN_METRICS.md](models/deepseek_v41_flash/results/GOLDEN_METRICS.md)). Four profile axes
  (category, exactness, concurrency, focus) pick the rest.
- **Lossless, compact state.** FP16 state carriers at about 3,200 bytes per token per card: the smallest lossless
  footprint in the comparison ([H7](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#h-kv-cache-and-state-memory)).

### v0.0.3-alpha

PP5 on 16 November 2026 used the tables and the pack with `serve --placement=pp5`. It held 5 sessions of 1M.
The reader comparison used the source and three replicas on 15 November.

On 16 Nov 2026 it was
ready in about 24 s, loading 195 GiB of host
memory at 16.6 GiB/s from three verified copies. That start read each copy with 2 PP loader readers; the default is now
4, which loaded real PP5 serves in 16.42 s against 17.03 s with 2
([`--reader_threads_per_copy`](USAGE.md#knob-reader_threads_per_copy)).

### v0.0.2-alpha and the November storage tests

The prepared start is the 6 November 2026 comparison. The PP5 Engram comparison followed on 8–9 November.
The latter compared reading blocks from disk a step at a time with keeping the same tables in RAM.

The reference build targets Linux x86-64 and an AMD Zen 4 CPU. Every weight
family also uses the original pack for shared tensors and Engram; runtime
Engram alone needs about 188.8 GiB of host RAM before other allocations.
Original balanced inference uses native PRO arithmetic, so results depend on
which layers the PRO owns. Hardware targets do not imply that every context,
concurrency or exactness combination is qualified.

- **Turbo load.** Verified copies of the model on every local NVMe drive are read in parallel as one weighted array,
  with O_DIRECT and io_uring, checking each chunk's digest as it is read. The engine finds the copies by their
  receipts, so there is no RAID to set up. A prepared model is serving in **30 s (EXL3 TP4) and 48 s (original PP5)**,
  against about 205 s to 10 minutes for the vLLM-based engines on the same cards
  ([A11](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#a-identity-provenance-packaging)).
- **Turbo Engram.** The 189 GiB of Engram n-gram tables stay in host RAM by default. When they don't fit, the engine
  keeps the largest share that does, reads the rest from NVMe and prints why. Disk tables are read a whole step at a
  time on io_uring threads for each copy, with every block verified and a stalled read retried on another copy.
  Serving PP5 from disk, a 131K-token cold prefill took **27.4 s against 27.2 s from RAM**. Decode was 2.2 % slower
  at one session and equal at four and eight ([ENGRAM_PLACEMENT.md](models/deepseek_v41_flash/ENGRAM_PLACEMENT.md)).

## Weights and profiles

These are the sources and descriptions that accompanied the results. The 1017 profiles and the 1214 pack and
maps are separate. See [model data](models/deepseek_v41_flash/MODEL_DATA.md) for the file checks.

| Weight format | Target GPU configuration |
| --- | --- |
| EXL3, A4NX (TP4_A4NX), FITQ (TP4_FITQ) and FITQ 2.0 (TP4_FITQ2 and PP4_FITQ2) | **4 × NVIDIA CMP 170HX** |
| Original FP8/FP4 weights, alone or under an A4NX map (PP5_A4NX) or a FITQ 2.0 folder (PP5_FITQ2) | **4 × NVIDIA CMP 170HX + 1 × NVIDIA RTX PRO 6000 Blackwell** |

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

| Profile | Scope |
| --- | --- |
| EXL3 balanced | Four-CMP TP4; separate quantized weight family. The default mixed-output identity gate has a recorded failure. |
| TP4_A4NX balanced | Four-CMP TP4 over the 2.2 bpw A4NX map, opt-in and lossy (93.89 % top-1 agreement on the golden corpus); 5 sessions of 1M on BATCH. |
| Original balanced | Original weights over PP5 with native PRO arithmetic. |
| Original exact | Bounded original PP THIN serial M1: one session, 512 total tokens. |
| FITQ 2.0, PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2 | Checkpoint 1214's original weights with the routed experts of a FITQ 2.0 folder, opt-in and lossy; 18, 10 and 4 sessions of 1M with the 2.60 bpw folder, 16, 2 and 1 with the 3.25 bpw one. |
| 1214 balanced, PP5 and TP4_FITQ | Checkpoint 1214 (since v0.0.14-beta) from its own data folder (`--model_dir`) on each split's all-balanced row; the 1214 quality and both splits' speeds [above](#quality-on-checkpoint-1214). |

The [server profile guide](models/deepseek_v41_flash/SERVER_PROFILES.md) lists the 169 serve option spellings of
the 6 November 2026 parser. Later options are in the [user manual](USAGE.md) and [knob catalogue](../tools/cli/KNOBS.md).

## Prompt arithmetic before v0.0.24-beta

### v0.0.24-beta development, December 2026, checkpoint 1214

The 2.60 map on TP4_FITQ2 with a PRO for sums, usual versus fast. These prompts differ from the
[release quality test](PRESETS.md#quality-against-the-original-weights). The comparison measured KL divergence
against original weights at 64 positions of each chat prompt and 128 of each other text.

| Prompts | Number | Usual answers | Second command |
| --- | ---: | ---: | ---: |
| Chat prompts, 500 to 3,500 tokens | 48\* | 0.00855\* | 0.00837\* |
| Chat prompts, 9,000 to 31,000 tokens | 48\* | 0.00091\* | 0.00115\* |
| Prose, code and technical texts, 400 to 3,700 tokens | 36\* | 0.02440\* | 0.02446\* |
| Prose, code and technical texts, 6,000 to 31,000 tokens | 96\* | 0.01969\* | 0.02004\* |

\* outdated: measured with a pre-release build of v0.0.24-beta (checkpoint 1214, test date not recorded).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W.
- **Host** AMD EPYC 9J14. **Program** a pre-release build of v0.0.24-beta (checkpoint 1214, test date not recorded).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ2, 2.60 map, 4,096 rows, `--tp_sum_card=2`, usual versus `--exactness=fast`. The 48 long chats used `--prefill_fast_math=29` instead of 61.

</details>

Every row stayed inside the limit set before the test, a rise of about 0.001. Code moves most: 0.00842 to 0.00909 on
the 32 long code texts. The first choice of word agreed with the original almost as often: 11,916 against 11,933
of 12,288 positions on the long texts.\*

\* outdated: pre-release build of v0.0.24-beta (checkpoint 1214, test date not recorded).

`--exactness=fast` also works on four cards, without `--tp_sum_card`. The averages are about the same there
(0.02004 on the long texts), but the test did not settle that the rise stays under the limit.\*

\* outdated: measured with a pre-release build of v0.0.24-beta (checkpoint 1214, test date not recorded).

## v0.0.11-beta development builds, 5–7 December 2026, checkpoint 1017

On 5 December the 3.0 bpw hybrid A4NX map at six rows with I8X2 operands gave NLL 0.110272
and mean KL 0.0365 on the 435 golden cases. At 1M with `--wide_rows=1024` the 256K and 1M
prompt rates were 3,773 and 3,594 tok/s. After the 1M prompt the server wrote 107.5 tok/s.\*

\* outdated: measured with a v0.0.11-beta development build on 5 December 2026 (checkpoint 1017).

Measured on the reference machine (5 Dec 2026, R&D builds `5f18e709`, `5040026c` and `30706a7e`; donor decode C1
structured/code/prose, C8 aggregate, Fraser C1 median stream and C8 aggregate, tok/s; the previous build's in
brackets):

| Serve at 65,536 tokens | C1 | C8 aggregate | Fraser C1 / C8 |
| --- | --- | --- | --- |
| TP4_FITQ, 8 sessions, BATCH with its fallback knobs (`30706a7e`, the default) | 327.0 / 236.0 / 160.9 (335.4 / 231.8 / 148.8, thin)\* | 848.4 / 546.6 / 426.7 (332.0 / 220.1 / 150.1, thin)\* | 216.9 / 344.0 (213.1 / 183.6)\* |
| TP4_FITQ, 8 sessions, thin steps (`5040026c`) | 335.4 / 231.8 / 148.8 (333.0 / 227.4 / 146.3)\* | 332.0 / 220.1 / 150.1 (328.8 / 216.4 / 147.7)\* | 213.1 / 183.6 (207.8 / 181.2)\* |
| TP4_FITQ, 7 sessions, BATCH (8 streams on 7) | 335.9 / 238.9 / 165.6\* | 696.5 / 476.5 / 400.0\* | 233.6 / 320.8\* |
| TP4_A4NX 2.2 bpw map, 8 sessions, BATCH | 380.3 / 259.9 / 195.8\* | 1,005.8 / 679.4 / 607.5\* | 275.1 / 444.1\* |

\* outdated: measured with development builds `5f18e709`, `5040026c` and `30706a7e` on 5 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, power limit not recorded).
- **Host** AMD EPYC 9J14. **Program** development builds `5f18e709`, `5040026c` and `30706a7e` on 5 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ or TP4_A4NX, 65,536 tokens, BATCH or thin as listed. Older result in brackets.

</details>

On 7 December the TP4_FITQ comparison of draft sharding at eight sessions of 65,536 tokens,
1,024 wide rows, BATCH and no draft layers gave 271.2 versus 259.8 tok/s at Fraser C1 and
557.1 versus 550.0 in all at C8 (T=0). With the draft sharded, widening draft work from
1 to 3 gave 462.3 versus 457.2 at C4 and 575.0 versus 557.1 at C8.\*

\* outdated: measured with a v0.0.11-beta development build on 7 December 2026 (checkpoint 1017).

## v0.0.16-beta, 21–22 December 2026, checkpoint 1214

TP4_FITQ with the K3 map. Each row used 48 fixed prompts at T=0. Stream rates are in tok/s.
The cold prompt had 50,023 tokens. The rates in parentheses are the other streams' during that prompt.

| Serve at 524,288 tokens, `--session_slots=max` | Sessions | Prompt step rows | 1 / 2 / 3 streams | 50K alone | 50K beside 2 streams (theirs) |
| --- | --- | --- | --- | --- | --- |
| default (concurrency=balanced): BATCH with `--tp_draft_layers=0` | 3\* | 1,024\* | 184.9 / 225.7 / 250.5\* | 15.3 s\* | 20.0 s (60.6)\* |
| `--concurrency=single`: thin steps, the rotation rung | 2\* | 2,048\* | 188.5 / 187.3 / 187.8\* | 13.3 s\* | 16.5 s (34.2)\* |

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, 150 W each).
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ, static pool, `--session_slots=max --context_tokens=524288`. BATCH and single settings as listed.

</details>

| Serve at 1,048,576 tokens, `--session_pool=elastic --session_slots=max` | Sessions | Prompt step rows | 1 / 2 / 4 streams | 50K alone | 50K beside 4 streams (theirs) |
| --- | --- | --- | --- | --- | --- |
| default (concurrency=balanced): BATCH with `--tp_draft_layers=0` | 8\* | 1,024\* | 184.9 / 225.3 / 268.9\* | 15.5 s\* | 19.9 s (77.3)\* |
| `--concurrency=single`: thin steps, the rotation rung | 5\* | 2,048\* | 186.8 / 185.7 / 186.4\* | 13.5 s\* | 17.6 s (51.6)\* |

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, 150 W each).
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ, `--session_pool=elastic --session_slots=max --context_tokens=1048576`. BATCH and single settings as listed.

</details>

**Exact details of long prompts, by map** (22 Dec 2026, v0.0.16's code, checkpoint 1214, 1M context, T=0). A prompt is a
list of notes; each question asks for one of ten words, or for one record's three figures, a record counted only with
all three right. Every word came back on every split and map. Records right:

| Prompt | Records asked | PP5, original weights | TP4_FITQ, K3 map (36127962) | TP4_FITQ, hybrid map (4697a8de) |
| --- | --- | --- | --- | --- |
| 109,351 tokens | 60\* | 27\* | 19\* | 21\* |
| 439,527 tokens | 60\* | 21\* | 30\* | 19\* |
| 887,429 tokens | 30\* | 13\* | 4\* | 12\* |
| 887,447 tokens, other numbers and words | 60\* | 40\* | 50\* | 33\* |

\* outdated: measured with Anemone v0.0.16-beta on 22 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on PP5 only.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.16-beta on 22 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** PP5 on the original weights or TP4_FITQ with the two maps listed, 1M context, temperature 0.

</details>

The order changes with the text: the K3 map is last on one prompt of 887K tokens and first on the other. PP5 gave more
records than the hybrid map on all four, by 1 to 7. A prompt is one text, so these runs name no better map for exact
details.\*

\* outdated: measured with Anemone v0.0.16-beta on 22 December 2026 (checkpoint 1214).

A separate prefix test sent 22,191- and 22,192-token prompts together with a shared 21K beginning,
one identity per session. The table gives seconds to the first token with 4,096 shared prefix tokens,
and with sharing off in parentheses.

| Split, sessions | 2 | 3 | 4 |
|---|---|---|---|
| PP5, 6 slots | 8.915, 10.258 (9.518, 9.574)\* | 9.772, 12.236, 12.281 (13.415..13.544)\* | 10.241, 14.743, 14.803, 14.865 (19.184..19.369)\* |
| TP4_FITQ K3, 2 slots | 15.735, 15.827 (15.659, 15.732)\* | 10.979, 11.069, 13.361 (15.746, 15.818, 18.119)\* | 10.998, 11.091, 15.006, 15.080 (15.751..19.798)\* |

\* outdated: measured with Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W + 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on PP5 only.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.16-beta on 21 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** `--cache_scope=1`. PP5, six slots. TP4_FITQ, two slots, `--wide_rows=512 --exl3_expert_rotation=2`. The third and fourth prompts on that split waited for a slot.

</details>

## v0.0.17-beta, 22 December 2026, checkpoint 1214

TP4_FITQ at 1M, static pool. Decode is per user in tok/s. The FP16 and decode columns are means of two starts.
INT8 is the median of six prompts in two starts at 1,024 rows and of three to six prompts on an earlier build
at 2,048 rows. `--fitq_prefill_form=0` selected FP16 and `1` selected INT8.

| Serve at 1,048,576 tokens | Map | Sessions | Prompt step rows | One user: structured / code / prose | Two users, each | Cold 50K prompt, INT8 | FP16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default (concurrency=balanced): BATCH with `--tp_draft_layers=0` | K3\* | 2\* | 1,024\* | 405.6 / 351.3 / 210.0\* | 269.4 / 232.8 / 145.0\* | 12.14 s\* | 14.63 s\* |
| `--session_slots=1`: thin steps, the rotation rung | K3\* | 1\* | 2,048\* | 403.9 / 345.1 / 210.9\* | | 11.00 s\* | 12.83 s\* |
| `--concurrency=single --session_slots=2`: thin steps | K3\* | 2\* | 1,024\* | 403.4 / 344.9 / 210.5\* | 203.4 / 173.7 / 100.0\* | not measured | 14.01 s\* |
| default (concurrency=balanced): BATCH with `--tp_draft_layers=0` | hybrid | 2\* | 1,024\* | 389.6 / 336.6 / 196.7\* | 260.2 / 224.6 / 143.1\* | 12.17 s\* | 14.42 s\* |
| `--session_slots=1`: thin steps, the rotation rung | hybrid | 1\* | 2,048\* | 387.3 / 330.6 / 188.4\* | | 11.05 s\* | 12.75 s\* |
| `--concurrency=single --session_slots=2`: thin steps | hybrid | 2\* | 1,024\* | 386.9 / 330.8 / 188.2\* | 194.8 / 154.1 / 92.7\* | not measured | 13.87 s\* |

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, 150 W each).
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ, K3 and hybrid maps, static pool, 1,048,576 tokens. Concurrency, session counts, steps, rows and arithmetic as listed.

</details>

The image encoder test with the K3 map and `--image_wide_blocks=1` gave first tokens
in 0.222, 0.758 and 0.981 s at 546, 1,120 and 1,344 pixels a side.\*

\* outdated: measured with Anemone v0.0.17-beta on 22 December 2026 (checkpoint 1214).

## v0.0.11-beta development, 5 December 2026, checkpoint 1017

The 3.0 bpw hybrid A4NX map and the effect of keeping the tail original on PP5_A4NX.
The four-card test used `--placement=tp4_a4nx`, the five-card test `--placement=pp5_a4nx`.
The date of the separate four-card width test was not recorded.

At 1M the 3.0 bpw map fits one session, and only with `--wide_rows=1024` (cards 1 and 3 hold its 640-column chunks:
58.5 GB of weights each); `--context_tokens=65536` without it serves five, with it ten for 11 % of cold prefill
(3,481 tok/s against 3,930; Fraser C4 decode 61.6 tok/s a stream either way).\*

\* outdated: checkpoint 1017, individual build and date of this width comparison not recorded.

On PP5_A4NX the map's original tail is `31-39`, so the serve takes the layout B31 (`layers 0..7: card 0; layers 8..15: card 1; layers
16..23: card 2; layers 24..30: card 3; layers 31..39: card 4`). Each card holds only its own layers' KV there, so this
serve fits 14 sessions of 1M (TP4_A4NX: one): 256K prefill 3,409 tok/s, 4 x 128K 3,468 tok/s and 293.6 tok/s decode
in all, 1M prefill 2,982 tok/s and 87.7 tok/s decode after it, Fraser C1 172.5 tok/s, C4 445.3 and all 14 sessions
490.1 tok/s in all; `--context_tokens=65536` fits 162 sessions (Fraser C1 168.1 tok/s). On the 54-case selection its
top-1 agreement is 97.44 %, NLL 0.098696, KL mean 0.0228 (on TP4_A4NX 97.17 %, NLL 0.104631; its layers 31-39 are
original here);
measured on an R&D build on 5 December 2026. With `--original-layers 9,24-26,28-39` (original tail `28-39`, so
`--layout` must be given) and the PRO from layer 30 (`--layout` with `layers 0..6: card 0; layers 7..13: card 1;
layers 14..22: card 2; layers 23..29: card 3; layers 30..39: card 4`, the rest as in B31's) it fits 11 sessions with
faster prefill: 256K 4,238 tok/s, 4 x 128K 4,225 tok/s and 298.5 tok/s decode in all, 1M prefill 3,925 tok/s and
87.0 tok/s decode after it, Fraser C1 173.7 tok/s, C4 434.7 and all 11 sessions 462.6 tok/s in all (115 sessions at
64K, C1 178.1); 97.64 %, NLL 0.097632, KL mean 0.0218 on the 54 cases.\*

\* outdated: measured with Anemone v0.0.11-beta development build on 5 December 2026 (checkpoint 1017).

## v0.0.15-beta, 20 December 2026, checkpoint 1214

On one NVMe drive with a 1M context, the hybrid TP4_FITQ map took 46.7 and 45.9 s from the
pack and 49.2 and 48.6 s from the official folder to reach `/health`. Other work occupied
the processors during the four starts. First token on a 1,143-token prompt took 1.02 to 1.03 s (1,110 to 1,121 tok/s).\*
The expert files held 163,080,883,938 bytes, the map 10,518,176 bytes and its descriptor 7,533 bytes.

\* outdated: measured with Anemone v0.0.15-beta on 20 December 2026 (checkpoint 1214).

## v0.0.10-beta pre-fix build, 3 December 2026, checkpoint 1017

TP4_A4NX BATCH on the 3 December build, with the earlier `cc50b71f` build in brackets for arrivals.
The 1M default started with four sessions. Four cold needles arrived together, followed by 256 tokens each.

| 4 x 1M at once | TP4_A4NX, v0.0.10-beta |
| --- | ---: |
| Sessions of 1M at startup | 4\* |
| Four 1M prompts at once: prefill, all (tok/s) | 3,808\* |
| Each prompt's first token, median / worst (s) | 1075 / 1075\* |
| Decode after it, all (tok/s) | 243.7\* |
| Needles found | 4 of 4\* |

\* outdated: measured with Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** `--placement=tp4_a4nx --session_slots=max`, 1M, BATCH.

</details>

At 65,536 tokens × 8, three short prompts sent 2, 6 and 10 s into a 52,905-token prompt
reached first token in 1.8, 1.8 and 1.7 s, then 1.7, 1.8 and 1.6 s. The long prompt took 20.0 s
both times (earlier build 1.7, 1.7, 1.9 and 19.9 s, then 1.8, 1.8, 1.7 and 20.0 s).\*

\* outdated: measured with Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).

| Prompts arriving into a nearly finished one | The nearly finished prompt (s) | The short one (s) | The second long one (s) | Second long prompt's tokens before the short one's first chunk |
| --- | ---: | ---: | ---: | ---: |
| TP4_A4NX at 1M, its defaults: 548,666-token prompts, 59,194 left; a 45,688-token prompt | 28.7 (46.2)\* | 13.4 (13.4)\* | 167.7 (167.9)\* | 0 (0)\* |
| TP4_A4NX at 1M, its defaults: 1,022,968-token prompts, 39,928 left; a 45,687-token prompt | 20.1 (25.8)\* | 24.8 (37.9)\* | 293.8 (293.4)\* | 0 (55,296)\* |

\* outdated: measured with Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_A4NX, BATCH, order 3. Times from each arrival.

</details>

On TP4_A4NX at 1M a 172,339-token prompt arriving when a 1,022,970-token prompt had 39,930 tokens left gave its first
token after 55.8 s (55.6), the long one's after 12.5 s (12.5).\*

\* outdated: measured with Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).

Two starts from one NVMe copy with no replica took 46.5 s each, including a restart after
the fit check chose BATCH.\* Donor C1 used five runs and C8 three batches per pass. Fraser C1 used
ten repetitions and C4/C8 three batches. The cold nine restarted with `--prefix_reuse=0`.

\* outdated: measured with Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).

| Documented balanced command, 65,536 tokens x 8 sessions | TP4_A4NX |
| --- | ---: |
| Donor C1 structured (tok/s) | 375.6\* |
| Donor C2 structured, all / per stream (tok/s) | 517.2 / 263.3\* |
| Donor C4 structured, all / per stream (tok/s) | 756.7 / 192.3\* |
| Donor C8 structured, all / per stream (tok/s) | 995.0 / 126.2\* |
| Donor C1 code (tok/s) | 276.3\* |
| Donor C2 code, all / per stream (tok/s) | 373.7 / 203.8\* |
| Donor C4 code, all / per stream (tok/s) | 505.5 / 137.0\* |
| Donor C8 code, all / per stream (tok/s) | 739.0 / 97.7\* |
| Donor C1 prose (tok/s) | 196.5\* |
| Donor C2 prose, all / per stream (tok/s) | 315.6 / 161.9\* |
| Donor C4 prose, all / per stream (tok/s) | 476.2 / 120.2\* |
| Donor C8 prose, all / per stream (tok/s) | 592.7 / 75.4\* |
| Strict cold prefill, nine requests (tok/s) | 3713.0\* |
| Fraser C1 per stream (tok/s) | 267.9\* |
| Fraser C1 end to end (tok/s) | 224.6\* |
| Fraser C1 first token, ms (tok/s) | 1426.0 (1,854)\* |
| Fraser C4, all, end to end (tok/s) | 373.1\* |
| Fraser C4 first token, ms (tok/s) | 5554.9 (476)\* |
| Fraser C8, all, end to end (tok/s) | 438.1\* |
| Fraser C8 first token, ms (tok/s) | 11105.8 (238)\* |
| Start to serving, median of the starts (s) | 46.5\* |

\* outdated: measured with Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.10-beta pre-fix build `abdc7836` on 3 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** `--placement=tp4_a4nx --session_slots=8 --concurrency=balanced`, 65,536 tokens, BATCH.

</details>

## v0.0.10-beta and v0.0.11-beta development, 1 and 5 December 2026, checkpoint 1017

The 435-case captures used six rows per step. On 1 December the A4NX map ran on TP4_EXL3
with `--exl3_unrated_map=1` and FP16 operands. On 5 December the FITQ map used I8X2 operands,
65,536 tokens, t3 except t2 in layers 18–22, plain squared error without a Hessian.

| Split | Weights | Cases | Positions | NLL | PPL | ΔNLL | Top-1 | Certain | Uncertain | KL mean | RMS Δlogit | Max \|Δlogit\| |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP4_EXL3 (TP4_A4NX's engine) | A4NX 2.2 bpw map, FP16 operands (1 Dec 2026)\* | 435\* | 66,409\* | 0.169101\* | 1.184240\* | +0.094945\* | 62,353 / 66,409 (93.89 %)\* | 59,677 / 61,643 (96.81 %)\* | 2,676 / 4,766 (56.15 %)\* | 0.09370\* | 1.0268\* | 117.61\* |
| TP4_FITQ (R&D) | FITQ map, in-tree t3 encode (5 Dec 2026)\* | 435\* | 66,409\* | 0.143977\* | 1.154858\* | +0.069821\* | 62,973 / 66,409 (94.83 %)\* | 60,167 / 61,643 (97.61 %)\* | 2,806 / 4,766 (58.88 %)\* | 0.05916\* | 0.8764\* | 62.54\* |

\* outdated: measured with development builds for Anemone v0.0.10-beta on 1 December and v0.0.11-beta (`5040026c`) on 5 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** development builds for Anemone v0.0.10-beta on 1 December and v0.0.11-beta (`5040026c`) on 5 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** R = 6, TP4_EXL3 with the A4NX map versus TP4_FITQ as described above.

</details>

On the 54 cases, A4NX with I8X2 versus FP16 gave NLL 0.159080 versus 0.159054 and top-1
94.31 % versus 94.35 %. The FP16 corpus capture gave NLL 0.1702 and top-1 93.94 % on
spark, top-1 90.20 % on r_reference.\*

\* outdated: Anemone v0.0.10-beta development, 1 December 2026 (checkpoint 1017).

| Capture | NLL | Top-1 | KL mean | RMS Δlogit | Max \|Δlogit\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP4_FITQ FITQ map (R&D), R = 6, 5 Dec 2026 (`5f18e709`) | 0.139644\* | 7,494 / 7,878 (95.13 %)\* | 0.05145\* | 0.8539\* | 47.79\* |

\* outdated: measured with Anemone development build `5f18e709` on 5 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone development build `5f18e709` on 5 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ, I8X2, 65,536 tokens, R = 6, certain 7,116 / 7,277 and uncertain 378 / 601.

</details>

## v0.0.14-beta and v0.0.15-beta, December 2026, checkpoint 1214

Golden 435 at full precision. The newer rows came from development builds. On 54 shared cases
the release executable gave the same scores for all 7,969 positions.

| Route | KL mean | KL p95 | KL p99 | KL > 1 | NLL | ΔNLL | Perplexity | Top-1 | Top-5 | Confident flips (p ≥ 0.90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP4_FITQ, hybrid map, v0.0.14-beta | 0.018528\* | 0.0948\* | 0.3302\* | 0.134 %\* | 0.10138\* | 0.01782\* | 1.1067\* | 97.224 %\* | 99.983 %\* | 38 (0.070 %)\* |
| TP4_FITQ, hybrid map, v0.0.15-beta's 1M start (`--exl3_expert_rotation=3`) | 0.018484\* | 0.0969\* | 0.3310\* | 0.136 %\* | 0.10114\* | 0.01759\* | 1.1064\* | 97.199 %\* | 99.986 %\* | 35 (0.064 %)\* |
| TP4_FITQ, K3 map, v0.0.14-beta | 0.020575\* | 0.1020\* | 0.3697\* | 0.193 %\* | 0.10369\* | 0.02013\* | 1.1093\* | 97.071 %\* | 99.988 %\* | 29 (0.053 %)\* |
| TP4_FITQ, K3 map, v0.0.15-beta's 1M start (`--exl3_expert_rotation=3`) | 0.020474\* | 0.1019\* | 0.3690\* | 0.187 %\* | 0.10378\* | 0.02023\* | 1.1094\* | 97.077 %\* | 99.982 %\* | 30 (0.055 %)\* |

\* outdated: measured with Anemone v0.0.14-beta and v0.0.15-beta in December 2026 (checkpoint 1214, individual capture dates not recorded).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.14-beta and v0.0.15-beta in December 2026 (checkpoint 1214, individual capture dates not recorded).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ, 1M on v0.0.15-beta with `--exl3_expert_rotation=3`.

</details>

Long prompts with the original balanced PP5 reference. Builds `4b9b22ea` (long54) and `96e3ac02`
(long54even, corrected compressor) gave identical logits on golden 54 with the hybrid map.
The release matched the long54even hybrid row at every position.

| Set | Map and start | KL mean | KL p95 | KL p99 | NLL | ΔNLL | Top-1 | Confident flips (p ≥ 0.90) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| long54, 6,751 positions | hybrid, v0.0.14-beta's start (`--exl3_expert_rotation=0 --wide_rows=512`)\* | 0.040891\* | 0.1835\* | 0.5639\* | 0.36522\* | 0.04251\* | 93.438 %\* | 3 of 3,885\* |
| long54 | hybrid, v0.0.15-beta's 1M start\* | 0.041508\* | 0.1885\* | 0.5758\* | 0.36588\* | 0.04317\* | 93.482 %\* | 7 of 3,885\* |
| long54 | K3, v0.0.14-beta's start\* | 0.048522\* | 0.2093\* | 0.7186\* | 0.37392\* | 0.05121\* | 93.171 %\* | 8 of 3,885\* |
| long54 | K3, v0.0.15-beta's 1M start\* | 0.048378\* | 0.2178\* | 0.6990\* | 0.37393\* | 0.05122\* | 93.320 %\* | 7 of 3,885\* |
| long54even, 6,853 positions | hybrid, v0.0.15-beta's 1M start\* | 0.040059\* | 0.1752\* | 0.5733\* | 0.36497\* | 0.03947\* | 93.842 %\* | 6 of 3,963\* |
| long54even | K3, v0.0.15-beta's 1M start\* | 0.047032\* | 0.2066\* | 0.6802\* | 0.37368\* | 0.04817\* | 93.171 %\* | 9 of 3,963\* |

\* outdated: measured with Anemone v0.0.15-beta development builds on 20 December 2026 (checkpoint 1214).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.15-beta development builds on 20 December 2026 (checkpoint 1214).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ, 1M. v0.0.14-beta start with `--exl3_expert_rotation=0 --wide_rows=512`, v0.0.15-beta start with `--exl3_expert_rotation=3`.

</details>

## v0.0.13-beta, 13–14 December 2026, checkpoint 1017

### FITQ 1.0 decode and TensorFold

The FITQ tensor-core MoE decode call of one layer, against TensorFold at
[aef8bcb6b](https://github.com/ashhart/TensorFold/tree/aef8bcb6b414225d9859a079ccb47596ec7c3677), built and run at the
same geometry on the same cards. TensorFold's head on 14 December (0f14daaf1) has the same FITQ kernel files.

- **Builds.** Anemone's v0.0.13 decode kernels (source `9b862940`, the release's kernel files) on the default path
  (`--fitq_decode_integer_sums=0`) and at value 5 (TP4_FITQ's `--exactness=fast` on `--category=code`), against
  TensorFold aef8bcb6b; v0.0.12-beta's board (source `ea49bf6d`) in brackets.
- **Widths.** K2.5, K2 and K3 on the board; the counts add t2p5dt3 (K2.5 gate/up with K3 down), composed run by run.
- **Row counts.** 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 and 64 decode rows a call; the board shows seven of them.
- **Timing.** Sustained graph replay on card 0 alone, each kind in ABBA order (ours, theirs, theirs, ours), with a
  20 ms power sampler; one lease a path (v0.0.12-beta's board: the median of three leases).
- **Calls.** A cell is a lead or a trail only when the gap is larger than the same-binary spread (the larger side's
  (max - min) / min); otherwise it is a tie.
- **Energy.** Millijoules a call: the median power over each run's sustained plateau times its time a call.
- **Identity.** Each lease ran the FITQ card test beside the timing: 90 identity lines the same, 0 different.

### Board

Microseconds and millijoules a call on card 0, v0.0.12-beta's in brackets. "Call" runs every launch from the operands
through the combine; TensorFold's "step" is its whole MoE step (or, up to 4 rows, its fed call when faster); "gate/up"
is the first matrix kernel alone. "Call at value 5" is the same call with `--fitq_decode_integer_sums=5`.

| Width | Rows | Anemone call, us | Call at value 5, us | TensorFold step, us | Anemone gate/up, us | TensorFold gate/up, us | Anemone call, mJ | TensorFold step, mJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K2.5 | 1\* | 36.4 (38.6)\* | 36.3\* | 39.2\* | 13.1 (13.1)\* | 21.7\* | 5.16 (5.41)\* | 6.01\* |
| K2.5 | 2\* | 61.1 (63.2)\* | 60.3\* | 53.9\* | 24.2 (24.3)\* | 28.5\* | 9.26 (9.55)\* | 8.11\* |
| K2.5 | 4\* | 97.4 (99.7)\* | 89.4\* | 85.6\* | 53.7 (53.8)\* | 48.7\* | 14.69 (15.04)\* | 12.96\* |
| K2.5 | 8\* | 166.1 (168.6)\* | 155.2\* | 151.9\* | 103.7 (104.1)\* | 95.4\* | 25.44 (25.81)\* | 23.32\* |
| K2.5 | 16\* | 325.1 (328.4)\* | 297.4\* | 302.3\* | 206.9 (207.2)\* | 192.9\* | 50.02 (50.61)\* | 46.18\* |
| K2.5 | 32\* | 568.9 (577.5)\* | 554.8\* | 537.4\* | 366.0 (367.9)\* | 345.0\* | 86.69 (88.11)\* | 82.56\* |
| K2.5 | 64\* | 906.2 (910.4)\* | 877.9\* | 842.3\* | 576.2 (573.7)\* | 537.9\* | 139.58 (140.30)\* | 130.72\* |
| K2 | 1\* | 36.1 (38.5)\* | 34.6\* | 35.5\* | 13.0 (12.9)\* | 20.5\* | 4.79 (5.19)\* | 5.40\* |
| K2 | 2\* | 54.7 (56.7)\* | 54.9\* | 52.6\* | 22.0 (22.0)\* | 26.1\* | 8.14 (8.58)\* | 7.98\* |
| K2 | 4\* | 88.2 (90.9)\* | 82.5\* | 81.5\* | 46.6 (46.8)\* | 43.8\* | 13.28 (13.85)\* | 12.34\* |
| K2 | 8\* | 148.0 (151.7)\* | 139.7\* | 138.5\* | 90.0 (90.0)\* | 82.5\* | 22.28 (23.03)\* | 21.16\* |
| K2 | 16\* | 289.5 (293.4)\* | 268.1\* | 270.7\* | 180.6 (182.6)\* | 168.4\* | 44.39 (45.03)\* | 41.20\* |
| K2 | 32\* | 446.6 (452.2)\* | 435.3\* | 415.3\* | 287.3 (287.9)\* | 264.0\* | 68.92 (69.78)\* | 63.72\* |
| K2 | 64\* | 795.7 (808.1)\* | 773.4\* | 720.5\* | 499.3 (500.8)\* | 452.2\* | 121.52 (124.25)\* | 110.40\* |
| K3 | 1\* | 38.5 (40.8)\* | 38.2\* | 36.7\* | 13.1 (13.1)\* | 17.9\* | 5.71 (6.19)\* | 5.52\* |
| K3 | 2\* | 65.6 (67.9)\* | 64.9\* | 56.4\* | 30.2 (30.3)\* | 30.9\* | 9.90 (10.32)\* | 8.57\* |
| K3 | 4\* | 104.3 (107.0)\* | 93.4\* | 98.9\* | 59.2 (59.6)\* | 59.3\* | 15.89 (16.14)\* | 15.13\* |
| K3 | 8\* | 180.2 (183.3)\* | 167.8\* | 165.9\* | 114.6 (115.2)\* | 104.8\* | 27.65 (28.11)\* | 25.56\* |
| K3 | 16\* | 358.2 (360.0)\* | 334.8\* | 333.6\* | 224.0 (225.7)\* | 214.9\* | 55.06 (55.41)\* | 51.23\* |
| K3 | 32\* | 619.5 (626.3)\* | 620.0\* | 584.8\* | 399.0 (399.3)\* | 378.4\* | 95.57 (95.31)\* | 89.48\* |
| K3 | 64\* | 1,076.5 (1,086.8)\* | 1,037.5\* | 991.7\* | 689.0 (690.7)\* | 644.8\* | 162.04 (165.59)\* | 151.88\* |

\* outdated: measured with Anemone v0.0.13-beta kernels and TensorFold `aef8bcb6b` on 14 December 2026 (checkpoint 1017, v0.0.12-beta controls in brackets).

<details>
<summary>Setup of this table</summary>

- **Cards** card 0 alone of 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.13-beta kernels and TensorFold `aef8bcb6b` on 14 December 2026 (checkpoint 1017, v0.0.12-beta controls in brackets).
- **Environment** not recorded.
- **Server** kernel test, command not recorded.
- **Profile and options** one layer, graph replay, ABBA, `--fitq_decode_integer_sums=0` and `5` versus TensorFold, v0.0.12-beta `ea49bf6d` controls.

</details>

### Leads, ties and trails

Each column has 48 cells: four widths at twelve row counts, t2p5dt3 composed run by run. With one lease a path the
same-binary spread is narrower than over v0.0.12-beta's three leases, so fewer cells are ties.

| Column | Lead | Tie | Trail | Lead / tie / trail at value 5 | Trail on v0.0.12-beta |
| --- | ---: | ---: | ---: | ---: | ---: |
| gate/up alone | 9\* | 1\* | 38\* | 21 / 7 / 20\* | 38\* |
| down alone | 38\* | 4\* | 6\* | 39 / 4 / 5\* | 10\* |
| both products | 12\* | 1\* | 35\* | 33 / 4 / 11\* | 35\* |
| Anemone call against TensorFold's products | 0\* | 0\* | 48\* | 4 / 2 / 42\* | 48\* |
| Anemone call against TensorFold's step | 2\* | 0\* | 46\* | 9 / 2 / 37\* | 46\* |
| all 240 cells | 61\* | 6\* | 173\* | 106 / 19 / 115\* | 177\* |

\* outdated: measured with Anemone v0.0.13-beta kernels and TensorFold `aef8bcb6b` on 14 December 2026 (checkpoint 1017, v0.0.12-beta controls in brackets).

<details>
<summary>Setup of this table</summary>

- **Cards** card 0 alone of 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.13-beta kernels and TensorFold `aef8bcb6b` on 14 December 2026 (checkpoint 1017, v0.0.12-beta controls in brackets).
- **Environment** not recorded.
- **Server** kernel test, command not recorded.
- **Profile and options** one layer, graph replay, ABBA, `--fitq_decode_integer_sums=0` and `5` versus TensorFold, v0.0.12-beta `ea49bf6d` controls.

</details>

**Where Anemone leads on the default path.**
- Down alone, 38 cells: every row count at K2, 2 to 64 rows at K2.5 but 24, and 2 to 16 and 48 rows at K3 (and
  t2p5dt3, which takes K3's down); at K2.5 13.0 us against 18.1 at 2 rows, 51.2 against 58.2 at 8.
- Both products at one row at every width (K2.5 22.3 us against 32.3, K2 20.1 against 32.1, K3 24.2 against 28.4,
  t2p5dt3 23.7 against 31.4); also at 2 rows at K2.5, K2 and t2p5dt3, at 4 rows at K2, K3 and t2p5dt3, at 6 rows at K2
  and at 3 rows at t2p5dt3.
- Gate/up at 1 and 2 rows at every width and at 3 rows at K2: at K2.5 13.1 us against 21.7 at one row, 24.2 against
  28.5 at two.
- The whole call leads TensorFold's whole step at one row at K2.5 (36.4 us against 39.2) and t2p5dt3 (36.6 against
  39.0), where v0.0.12-beta tied.

**At value 5** 106 cells lead (61 on the default path). Value 5 runs value 3's gate/up forms (the row table), so the
gate/up leads 21 cells and both products 33, and the whole call leads TensorFold's step at 9 cells: one row at K2.5, K2
and t2p5dt3, 4 rows at K3, 12 rows at K2 and K3, 16 rows at K2.5, K2 and t2p5dt3 (K2.5 at 16 rows 297.4 us against
301.4, K3 at 4 rows 93.4 against 98.9).

**Where Anemone trails.**
- Gate/up from 3 rows up on the default path, 38 cells: at K2.5 103.7 us against 95.4 at 8 rows, 576.2 against 537.9
  at 64. The trellis decode main loop and its surroundings have to get faster.
- Down at one row at K2.5 and K3: 10.4 and 10.6 us against 9.9 and 9.8 (K2 leads, 8.5 against 11.5).
- The glue, the call less its products (the operands, the activation and the combine): 14.1 us at K2.5 one row (36.4
  against 22.3; v0.0.12-beta 16.3) and 35.7 us at 64 rows (906.2 against 870.5; v0.0.12-beta 39.4), where TensorFold's
  step adds 6.9 us to its products at one row and nothing measurable at 64. So on the default path the call trails
  TensorFold's step at every row count and width but one row at K2.5 and t2p5dt3.
- Energy follows time: the call's millijoules fell from v0.0.12-beta's in 20 of the board's 21 cells (K3 at 32 rows
  95.57 against 95.31) and stay above TensorFold's step wherever the call trails it but at K2 one row (4.79 against
  5.40, at a call 0.6 us slower).\*

\* outdated: measured with Anemone v0.0.13-beta kernels and TensorFold `aef8bcb6b` on 14 December 2026 (checkpoint 1017, v0.0.12-beta controls in brackets).

**Exactness.** The decode glue runs in FP64 in a fixed order (the operands' Hadamard transform and peak, the
activation's sum over slices, the combine), so on the default path a call's outputs are bit-identical from run to run
and at every row count. Values 1 to 4 round each scale group's exact integer gate/up sum once where value 0 rounds each
slice to FP32: higher precision, not value 0's bits (3 and 4 give 1 and 2's bits). Value 5 adds TensorFold's down
arithmetic: its bits differ from value 0's, and a row's bits still do not depend on the call's rows. Each path's
digests were equal on all four CMPs (36 of 36 width, row and arm cells for value 0 and value 5), and four 1..64..1 row
sweeps of value 5 were batch-invariant.\*

\* outdated: measured with Anemone v0.0.13-beta kernels and TensorFold `aef8bcb6b` on 14 December 2026 (checkpoint 1017, v0.0.12-beta controls in brackets).

### FITQ 1.0 quality

**The published FITQ model.** v0.0.13-beta publishes the encoder's best map as
[anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw):
the routed experts of its 34 FITQ layers in Anemone's EXL3 layout (36 files, 163,070,325,018 bytes, each file's
SHA-256 in `SHA256SUMS`), served with the official checkpoint at exactly the byte budget of the public v3 map
(434,862,387,200 bytes, with v3's layer widths; layers 9, 24-26, 28 and 29 keep their original experts). The map
rebuilt from those files alone by `make_hybrid.py` and `make_virtual_pack.py` has the same served bytes, segments,
sources and descriptor, apart from the map's own name and the two JSON files' SHA-256, as the measured one.
The published map used block LDLQ and an end-to-end row-scale refit. It was also the best
map measured in v0.0.12-beta. The v3 map is the hybrid of
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v3 over the
[Mbelli1 FITQ 3.0 bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) checkpoints; r1 is
[Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB);
A4NX 3.0 is [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB)
on TP4_A4NX, at its own byte count.

**Held-out dev set, equal bytes.** 1,385 windows of 511 positions, 707,735 positions in all, scored on TP4_FITQ
against the original model's PP5 output. KL is over the reference's 64 most likely tokens and one pooled tail bin.
Differences are paired, ± one bootstrap standard error over texts (2,000 resamples).

| | Anemone FITQ (published) | v3 | r1 | A4NX 3.0 |
| --- | ---: | ---: | ---: | ---: |
| Bytes | 434,862,387,200\* | 434,862,387,200\* | 432,989,106,176\* | its own |
| KL | 0.057504 (0.057504)\* | 0.055787\* | 0.060120\* | 0.06712\* |
| NLL | 1.746614 (1.746614)\* | 1.750802\* | 1.752409\* | 1.74694\* |
| PPL | 5.73515 (5.73515)\* | 5.75922\* | 5.76848\* | 5.73702\* |
| Top-1 agreement with the original | 92.045 % (92.045 %)\* | 92.221 %\* | 91.961 %\* | 91.43 %\* |
| KL 95th / 99th percentile | 0.2383 / 0.7334\* | 0.2332 / 0.7192\* | 0.2534 / 0.7841\* | |
| Top-1 changes where the original is at least 90 % sure | 0.2544 %\* | 0.2225 %\* | 0.2482 %\* | |

\* outdated: measured with Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W, plus 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on five-card runs.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ and TP4_A4NX, top 64 plus one tail bin against original PP5.

</details>

Values in brackets are v0.0.12-beta's best map's, the same map. The A4NX 3.0 column is the engine's existing score of
that map on the same windows (TP4_A4NX), not an equal-byte comparison; against it the published model's KL is
-0.00961 ± 0.00041 and its NLL -0.00033 ± 0.00084.

The original model scores NLL 1.743992 (PPL 5.72013) on the same positions.\*

\* outdated: measured with Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).

**A second held-out set, measured differently (labelled; not combined with the dev set).** The encoder's own
forward (`tp4_bf16` recipe, full-vocabulary KL against the original model) on the even half of 92 fresh sequences
(46 sequences, 61,328 positions), which chose the published map among this cycle's candidates:

| fresh92 held-out half | Anemone FITQ (published) | v3 |
| --- | ---: | ---: |
| KL | 0.033447\* | 0.044179\* |
| Top-1 agreement with the original | 94.914 %\* | 94.037 %\* |

\* outdated: measured with Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** `tp4_bf16`, full vocabulary, 46 sequences, 61,328 positions.

</details>

On this set the published map leads v3; on the dev set v3 leads. The two differ in texts, positions, KL partition
and forward (the engine's TP4_FITQ against PP5 output, or the measure's BF16 recipe), so neither number stands in for
the other.

**Extended metrics of the published map**, from a re-score with an extended score store (at every position the
candidate's log-probabilities at the reference's 64 tokens, its maximum and its top five). The extended build's
ordinary scores are byte-identical to the scoring build's on a calibration fixture and on all 1,385 dev windows, and
its new values match a full-vocabulary recomputation to 1e-14. Values ± one bootstrap standard error.

| Metric | Anemone FITQ (published) | Original model |
| --- | ---: | ---: |
| Reverse KL (candidate against original), 64 + tail partition | 0.05653 ± 0.00102\* | |
| Jensen-Shannon divergence, same partition | 0.01201 ± 0.00022\* | |
| Original's top-1 within the candidate's top five | 99.656 % ± 0.011\* | |
| Top-five overlap with the original's top five | 86.83 % ± 0.07\* | |
| Same top-five set | 45.22 % ± 0.22\* | |
| Text token within the top five | 83.52 %\* | 83.57 %\* |
| Mean reciprocal rank of the text token (top five) | 0.72711\* | 0.72781\* |
| Mean entropy (64 + tail partition) | 0.88039\* | 0.88172\* |
| Mean absolute entropy change a position | 0.0905 ± 0.0013\* | |
| Mean maximum probability | 0.74617\* | 0.74720\* |
| Calibration error (15 bins, against the text token) | 0.08950\* | 0.08969\* |
| Probability on the original's top-1 token | 0.73350\* | 0.74720\* |

\* outdated: measured with Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W, plus 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on five-card runs.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ against PP5, extended score store, same 1,385 windows.

</details>

**Public golden corpus.** The [golden dataset](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)'s 381
held-out cases (58,531 positions), scored against the exact model over the full vocabulary. Differences are paired, ±
one case-clustered bootstrap standard error (2,000 resamples):

| | Anemone FITQ (published) | v3 | A4NX 3.0 | Published - v3 |
| --- | ---: | ---: | ---: | ---: |
| KL | 0.027879 (0.031635)\* | 0.029063\* | 0.037615\* | -0.001184 ± 0.000593\* |
| NLL | 0.100696 (0.105754)\* | 0.100088\* | 0.111031\* | +0.000608 ± 0.001066\* |
| Top-1 agreement with the exact model | 97.041 % (96.778 %)\* | 97.084 %\* | 96.504 %\* | -0.043 ± 0.072 points\* |

\* outdated: measured with Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).

<details>
<summary>Setup of this table</summary>

- **Cards** 4 × NVIDIA CMP 170HX 64 GB (74 SM cores each, x16 cap mod only, PCIe Gen2 x16), each limited to 150 W, plus 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (188 SM cores, PCIe Gen5 x16), limited to 400 W on five-card runs.
- **Host** AMD EPYC 9J14. **Program** Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).
- **Environment** not recorded.
- **Server** command not recorded.
- **Profile and options** TP4_FITQ and TP4_A4NX, full vocabulary against exact PP5.

</details>

Values in brackets are v0.0.12-beta's golden figures, which were on an earlier block-LDLQ map, not on its best map.
On this set the published map has a lower KL than v3 (the 95 % interval [-0.002275, +0.000037] just reaches zero),
NLL and top-1 agreement at noise: the reverse of the dev set's KL order. Against A4NX 3.0 it is lower on KL
(-0.009736 ± 0.000762) and NLL (-0.010335 ± 0.001181), and higher on top-1 agreement (+0.536 ± 0.078 points).\*

\* outdated: measured with Anemone v0.0.13-beta on 13–14 December 2026 (checkpoint 1017).
