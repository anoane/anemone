<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The FITQ 2.0 presets: boot scripts, fast against usual, every table

Checkpoint 1214 of DeepSeek-V4.1-Flash with a FITQ 2.0 folder of routed experts, on v0.0.24-beta. This page has the ten
ways to start it, a script for each that starts it at every boot, what fast switches, and the
measurements of all ten with both maps. The [README](../README.md#pp5-and-the-map-splits-on-checkpoint-1214-v0024-beta)
compares the release with the one before.

- [Which preset](#which-preset)
- [Start one, now and at every boot](#start-one-now-and-at-every-boot)
- [What fast switches](#what-fast-switches)
- [Prompts of every length](#prompts-of-every-length)
- [Writing, alone and with several users](#writing-alone-and-with-several-users)
- [The MIA and Fraser benchmarks](#the-mia-and-fraser-benchmarks)
- [Quality against the original weights](#quality-against-the-original-weights)
- [How it was measured](#how-it-was-measured)
- [Credits](#credits)

## Which preset

| Preset | Cards | Answers | Take it for |
| --- | --- | --- | --- |
| `tp4_fitq2` | four CMP 170HX | usual | one user or a few: the fastest writing |
| `tp4_fitq2_fast` | the same | can change | the same, long prompts are read faster |
| `tp4_fitq2_pro` | the same and a free RTX PRO 6000 that helps to read prompts | the usual ones, bit for bit those of four cards at the same rows a chunk | long prompts with unchanged answers |
| `tp4_fitq2_pro_fast` | the same | can change | the fastest prompts |
| `pp4_fitq2` | four CMP 170HX, whole layers on each | usual | many sessions on four cards, images, narrow PCIe links |
| `pp4_fitq2_fast` | the same | can change | the same, long prompts are read faster |
| `pp4_fitq2_long` | the same | can change | one user or a few with long prompts: they are read much faster, there are fewer sessions |
| `pp5_fitq2` | the same and the RTX PRO 6000, which holds layers too | usual | many users, images |
| `pp5_fitq2_fast` | the same | can change | the same, long prompts are read faster |
| `pp5_fitq2_long` | the same | can change | a few users with long prompts: they are read much faster, there are fewer sessions |

The maps: "2.60" is [Morrowmake's folder of 2.60 bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw),
"3.25" [AdrienBrault's of 3.25 bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw). The
larger one is closer to the original weights and leaves room for fewer sessions. A session is always 1,048,576 tokens.

| Map | Preset | Sessions of 1M | Rows a prompt chunk, alone / beside users | Free on the fullest card, MiB |
| --- | --- | ---: | ---: | ---: |
| 2.60 | `tp4_fitq2` | 4 | 2,048 / 1,024 | 1,222 |
| 2.60 | `tp4_fitq2_fast` | 4 | 4,096 / 1,024 | 478 |
| 2.60 | `tp4_fitq2_pro` | 4 | 4,096 / 1,024 | 664 |
| 2.60 | `tp4_fitq2_pro_fast` | 4 | 4,096 / 1,024 | 472 |
| 2.60 | `pp4_fitq2` | 10 | 1,024 | 476 |
| 2.60 | `pp4_fitq2_fast` | 9 | 2,048 | 1,216 |
| 2.60 | `pp4_fitq2_long` | 6 | 2,048 | 1,360 |
| 2.60 | `pp5_fitq2` | 18 | 1,024 | 1,050 |
| 2.60 | `pp5_fitq2_fast` | 18 | 2,048 | 454 |
| 2.60 | `pp5_fitq2_long` | 11 | 2,048 | 2,126 |
| 3.25 | `tp4_fitq2` | 1 | 2,048 | 736 |
| 3.25 | `tp4_fitq2_fast` | 1 | 2,048 | 616 |
| 3.25 | `tp4_fitq2_pro` | 1 | 2,048 | 740 |
| 3.25 | `tp4_fitq2_pro_fast` | 1 | 2,048 | 628 |
| 3.25 | `pp4_fitq2` | 2 | 2,048 | 1,126 |
| 3.25 | `pp4_fitq2_fast` | 2 | 2,048 | 1,110 |
| 3.25 | `pp4_fitq2_long` | 2 | 2,048 | 810 |
| 3.25 | `pp5_fitq2` | 16 | 1,024 | 550 |
| 3.25 | `pp5_fitq2_fast` | 15 | 2,048 | 1,792 |
| 3.25 | `pp5_fitq2_long` | 8 | 2,048 | 2,068 |

## Start one, now and at every boot

The scripts are in [tools/serving/boot/](../tools/serving/boot). Set the paths and `MAP_BITS` in `boot.env` there once.
Then, for the preset you chose:

```sh
bash tools/serving/boot/tp4_fitq2.sh print           # the command, nothing is started
bash tools/serving/boot/tp4_fitq2.sh serve           # the server in the foreground
bash tools/serving/boot/tp4_fitq2.sh unit            # the systemd unit, nothing is written
sudo bash tools/serving/boot/tp4_fitq2.sh install    # a service: it starts now and at every boot
sudo bash tools/serving/boot/tp4_fitq2.sh remove     # stops it and takes it out of the boot
```

All presets share one service name, because they need the same cards: installing another one replaces the first.
`sudo env START=0 bash ... install` waits for the next boot. The first install makes the key file with one user, `me`.
The `_pro` scripts find the RTX PRO 6000 by its name; `HELPER_CARD` in `boot.env` names it where that fails.
For `serve` set `KEY_FILE` to a file of yours with mode 600.

What each script starts, behind `CUDA_DEVICE_ORDER=PCI_BUS_ID anemone serve` and before the paths, the port and the key
file. `N` is the RTX PRO 6000's number:

| Script | 2.60 map | 3.25 map |
| --- | --- | --- |
| `tp4_fitq2.sh` | `--placement=tp4_fitq2` | `--placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048` |
| `tp4_fitq2_fast.sh` | `--placement=tp4_fitq2 --exactness=fast` | `--placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --exactness=fast --prefill_join_tail=0 --prefill_fast_math=17` |
| `tp4_fitq2_pro.sh` | `--placement=tp4_fitq2 --tp_sum_card=N` | `--placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --tp_sum_card=N` |
| `tp4_fitq2_pro_fast.sh` | `--placement=tp4_fitq2 --tp_sum_card=N --exactness=fast` | `--placement=tp4_fitq2 --concurrency=multiple --wide_rows=2048 --tp_sum_card=N --exactness=fast` |
| `pp4_fitq2.sh` | `--placement=pp4_fitq2` | `--placement=pp4_fitq2 --concurrency=single --wide_rows=2048` |
| `pp4_fitq2_fast.sh` | `--placement=pp4_fitq2 --wide_rows=2048 --prefill_fast_math=1` | `--placement=pp4_fitq2 --concurrency=single --wide_rows=2048 --prefill_fast_math=1` |
| `pp4_fitq2_long.sh` | the same and a `--layout` | the same and a `--layout` |
| `pp5_fitq2.sh` | `--placement=pp5_fitq2` | `--placement=pp5_fitq2` |
| `pp5_fitq2_fast.sh` | `--placement=pp5_fitq2 --wide_rows=2048 --prefill_fast_math=1` | `--placement=pp5_fitq2 --wide_rows=2048 --prefill_fast_math=1` |
| `pp5_fitq2_long.sh` | the same, a `--layout` and `--fitq2_original_from=40` | the same and a `--layout` |

The layouts are long: `print` shows them. On TP4_FITQ2 the 3.25 map leaves room for one session, and the additional words make its answers faster than the plain start does.
All twenty starts, ten scripts with two maps, were really made with the release executable on 30 December 2026: each was up
after 34 to 62 s with the sessions of the table above, answered a question and stopped cleanly, and `systemd-analyze verify` took
every unit.

## What fast switches

Fast changes how a prompt is read. Writing an answer uses the same arithmetic as before. It is off unless you ask for
it, and the engine reads no environment variable for it.

**On TP4_FITQ2 it is `--exactness=fast`.** These three options are all it sets, and one given by hand wins:

| Option | 2.60, four cards: usual -> fast | 2.60 with the PRO | 3.25, four cards | 3.25 with the PRO |
| --- | --- | --- | --- | --- |
| [`--wide_rows`](USAGE.md#knob-wide_rows), rows a prompt chunk | 2,048 -> 4,096 | 4,096 -> 4,096 | 2,048 -> 2,048 | 2,048 -> 2,048 |
| [`--prefill_fast_math`](USAGE.md#knob-prefill_fast_math), a sum of the bits below | 0 -> 49 | 0 -> 61 | 0 -> 17 | 0 -> 29 |
| [`--prefill_join_tail`](USAGE.md#knob-prefill_join_tail), the end of a prompt in one step | 0 -> 3 | 0 -> 3 | 0 -> 0 | 0 -> 0 |

| Bit of `--prefill_fast_math` | What it changes | Needs |
| ---: | --- | --- |
| 1 | router scores, the residual mix and the attention projections on the tensor cores, in another order of sums | |
| 4 | the RTX PRO 6000 computes the shared expert and a part of the attention inputs in its own arithmetic | `--tp_sum_card` |
| 8 | sums between the cards travel as INT8 with a scale per 128 values | `--tp_sum_card` |
| 16 | attention reads its keys once, the weights are rounded a group at a time | |
| 32 | the joined step's sums travel as INT8 too | `--wide_rows=4096` and `--prefill_join_tail=3` |

**On PP4_FITQ2 and PP5_FITQ2 it is two other options,** because `--exactness=fast` sets nothing for prompts there:

| Option | Usual -> fast |
| --- | --- |
| [`--wide_rows`](USAGE.md#knob-wide_rows), rows a prompt chunk | 1,024 -> 2,048; PP4_FITQ2 with the 3.25 map has 2,048 already |
| [`--prefill_fast_math`](USAGE.md#knob-prefill_fast_math) | 0 -> 1, bit 1 of the table: here router scores and the residual mix on the CMP cards, in chunks of 512 rows and more |

The other bits need sums between cards or TP4_FITQ2's attention, and the joined end of a prompt exists on TP4_FITQ2
alone. Chunks of 4,096 rows are accepted on the pipelines, but with the 2.60 map they made a prompt of 60,000 tokens
slower: 16.1 s in place of 13.5 on PP4_FITQ2 and 12.6 in
place of 10.1 on PP5_FITQ2, one start each. The larger chunks take the memory of one session from PP4_FITQ2 with the 2.60 map (9 in place of 10)
and from PP5_FITQ2 with the 3.25 map (15 in place of 16).

**The `_long` scripts are fast and a [`--layout`](USAGE.md#knob-layout) for long prompts.** Only the first 20 of the 40
layers read the whole of a long prompt. The usual cuts lay them on two cards of PP4_FITQ2 and on three of PP5_FITQ2, and the
other cards wait. Here they lie on all four CMP cards, which read at the same time (three cards on PP4_FITQ2 with the 3.25
map, where four leave room for one session only). It costs sessions, because the cards fill less evenly; a
step of the writing passes each CMP card twice; and users who write beside somebody's long prompt slow down more. So take it for
one user or a few whose prompts are long, and the usual or the fast start for many users. On PP5_FITQ2 with the 2.60 map
the usual start keeps the original weights of layers 32 to 39; `_long` has no room for them and takes the map there too
(`--fitq2_original_from=40`), which the [quality tables](#quality-against-the-original-weights) show.

`--tp_sum_card=N` alone is not part of fast: the answers stay the usual ones. In the scripts the choice is the file you
run; in the [recipe on Hugging Face](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1214-fitq2-3.25bpw-anemone-recipe) it is also
`EXACTNESS=fast` and `HELPER_CARD=N` in `recipe.env`.

What it gives and what it costs, usual -> fast:

| Map | Split | First token of 2,000 tokens, ms | of 8,000 | of 60,000 | One user writes a story, tok/s | 28 long prompts: KL, same first choice | 54 others: KL, same first choice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.60 | TP4_FITQ2, four cards | 794 -> 767 | 1,997 -> 1,394 | 9,724 -> 8,041 | 151.1 -> 151.2 | 0.0544 -> 0.0549, 92.44 -> 92.86 % | 0.0604 -> 0.0604, 92.11 -> 92.28 % |
| 2.60 | TP4_FITQ2 with the PRO | 795 -> 468 | 1,982 -> 1,052 | 8,603 -> 6,054 | 151.1 -> 151.7 | 0.0544 -> 0.0554, 92.44 -> 92.66 % | 0.0604 -> 0.0608, 92.11 -> 92.15 % |
| 2.60 | PP4_FITQ2 | 780 -> 783 | 2,196 -> 2,067 | 13,501 -> 11,467 | 94.1 -> 94.2 | 0.0546 -> 0.0548, 92.75 -> 92.69 % | 0.0602 -> 0.0614, 92.53 -> 92.19 % |
| 2.60 | PP4_FITQ2, `_long` | 780 -> 737 | 2,196 -> 1,470 | 13,501 -> 5,917 | 94.1 -> 92.3 | 0.0546 -> 0.0548, 92.75 -> 92.69 % | 0.0602 -> 0.0614, 92.53 -> 92.19 % |
| 2.60 | PP5_FITQ2 | 606 -> 627 | 1,785 -> 1,743 | 10,141 -> 8,886 | 106.8 -> 106.9 | 0.0409 -> 0.0415, 93.28 -> 93.00 % | 0.0474 -> 0.0489, 92.95 -> 92.59 % |
| 2.60 | PP5_FITQ2, `_long` | 606 -> 613 | 1,785 -> 1,512 | 10,141 -> 6,010 | 106.8 -> 114.1 | 0.0409 -> 0.0549, 93.28 -> 92.61 % | 0.0474 -> 0.0617, 92.95 -> 92.02 % |
| 3.25 | TP4_FITQ2, four cards | 812 -> 783 | 2,079 -> 1,974 | 10,024 -> 9,062 | 140.5 -> 140.7 | 0.0269 -> 0.0273, 95.26 -> 94.70 % | 0.0302 -> 0.0305, 94.48 -> 94.11 % |
| 3.25 | TP4_FITQ2 with the PRO | 810 -> 782 | 2,029 -> 1,889 | 9,150 -> 7,551 | 140.6 -> 140.7 | 0.0269 -> 0.0272, 95.26 -> 94.78 % | 0.0302 -> 0.0305, 94.48 -> 94.18 % |
| 3.25 | PP4_FITQ2 | 779 -> 781 | 2,117 -> 2,025 | 11,588 -> 10,967 | 98.2 -> 98.4 | 0.0290 -> 0.0285, 94.31 -> 94.34 % | 0.0314 -> 0.0322, 94.08 -> 93.99 % |
| 3.25 | PP4_FITQ2, `_long` | 779 -> 830 | 2,117 -> 1,780 | 11,588 -> 7,356 | 98.2 -> 98.6 | 0.0290 -> 0.0285, 94.31 -> 94.34 % | 0.0314 -> 0.0322, 94.08 -> 93.99 % |
| 3.25 | PP5_FITQ2 | 595 -> 624 | 1,805 -> 1,774 | 10,101 -> 8,826 | 104.8 -> 104.8 | 0.0289 -> 0.0286, 94.31 -> 94.67 % | 0.0313 -> 0.0323, 93.99 -> 93.99 % |
| 3.25 | PP5_FITQ2, `_long` | 595 -> 648 | 1,805 -> 1,552 | 10,101 -> 6,197 | 104.8 -> 109.5 | 0.0289 -> 0.0284, 94.31 -> 94.56 % | 0.0313 -> 0.0322, 93.99 -> 93.93 % |

## Prompts of every length

One prompt alone that the server has not seen before, 1M of context. Milliseconds to the first token.

**2.60 map**

| Prompt tokens | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 55 | 55 | 55 | 55 | 58 | 57 | 55 | 48 | 48 | 49 |
| 500 | 373 | 225 | 375 | 225 | 370 | 371 | 348 | 294 | 294 | 286 |
| 1,000 | 577 | 569 | 576 | 298 | 642 | 645 | 610 | 489 | 490 | 503 |
| 2,000 | 794 | 767 | 795 | 468 | 780 | 783 | 737 | 606 | 627 | 613 |
| 2,700 | 1,065 | 690 | 1,063 | 618 | 1,024 | 927 | 849 | 802 | 768 | 764 |
| 4,000 | 1,365 | 865 | 1,350 | 684 | 1,474 | 1,251 | 978 | 1,124 | 1,042 | 957 |
| 8,000 | 1,997 | 1,394 | 1,982 | 1,052 | 2,196 | 2,067 | 1,470 | 1,785 | 1,743 | 1,512 |
| 16,000 | 3,161 | 2,395 | 3,003 | 1,930 | 3,919 | 3,574 | 2,457 | 3,071 | 2,985 | 2,534 |
| 32,000 | 5,622 | 4,450 | 5,122 | 3,365 | 7,459 | 6,432 | 3,622 | 5,678 | 5,128 | 3,697 |
| 60,000 | 9,724 | 8,041 | 8,603 | 6,054 | 13,501 | 11,467 | 5,917 | 10,141 | 8,886 | 6,010 |

**3.25 map**

| Prompt tokens | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 77 | 78 | 77 | 77 | 60 | 60 | 64 | 48 | 49 | 53 |
| 500 | 412 | 412 | 413 | 413 | 374 | 375 | 390 | 298 | 299 | 309 |
| 1,000 | 613 | 601 | 610 | 601 | 642 | 643 | 694 | 500 | 501 | 528 |
| 2,000 | 812 | 783 | 810 | 782 | 779 | 781 | 830 | 595 | 624 | 648 |
| 2,700 | 1,089 | 1,071 | 1,092 | 1,072 | 953 | 920 | 931 | 801 | 768 | 790 |
| 4,000 | 1,403 | 1,364 | 1,390 | 1,338 | 1,296 | 1,252 | 1,159 | 1,142 | 1,074 | 993 |
| 8,000 | 2,079 | 1,974 | 2,029 | 1,889 | 2,117 | 2,025 | 1,780 | 1,805 | 1,774 | 1,552 |
| 16,000 | 3,280 | 3,036 | 3,101 | 2,729 | 3,651 | 3,464 | 2,695 | 3,071 | 3,003 | 2,608 |
| 32,000 | 5,796 | 5,305 | 5,393 | 4,570 | 6,527 | 6,168 | 4,398 | 5,651 | 5,113 | 3,819 |
| 60,000 | 10,024 | 9,062 | 9,150 | 7,551 | 11,588 | 10,967 | 7,356 | 10,101 | 8,826 | 6,197 |

The same as prompt speed, tokens a second:

**2.60 map**

| Prompt tokens | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 727 | 728 | 726 | 727 | 694 | 698 | 726 | 830 | 837 | 822 |
| 500 | 1,342 | 2,223 | 1,333 | 2,222 | 1,352 | 1,349 | 1,437 | 1,701 | 1,700 | 1,751 |
| 1,000 | 1,733 | 1,758 | 1,735 | 3,360 | 1,557 | 1,551 | 1,639 | 2,046 | 2,042 | 1,989 |
| 2,000 | 2,519 | 2,607 | 2,516 | 4,271 | 2,565 | 2,554 | 2,713 | 3,298 | 3,190 | 3,262 |
| 2,700 | 2,535 | 3,914 | 2,540 | 4,370 | 2,636 | 2,914 | 3,181 | 3,367 | 3,515 | 3,535 |
| 4,000 | 2,930 | 4,626 | 2,963 | 5,849 | 2,713 | 3,198 | 4,091 | 3,559 | 3,837 | 4,182 |
| 8,000 | 4,005 | 5,740 | 4,037 | 7,603 | 3,644 | 3,870 | 5,444 | 4,481 | 4,590 | 5,292 |
| 16,000 | 5,062 | 6,682 | 5,328 | 8,288 | 4,083 | 4,476 | 6,511 | 5,210 | 5,361 | 6,315 |
| 32,000 | 5,692 | 7,191 | 6,247 | 9,509 | 4,290 | 4,975 | 8,836 | 5,636 | 6,240 | 8,655 |
| 60,000 | 6,170 | 7,462 | 6,975 | 9,911 | 4,444 | 5,233 | 10,140 | 5,916 | 6,752 | 9,984 |

**3.25 map**

| Prompt tokens | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 517 | 516 | 517 | 517 | 667 | 664 | 627 | 826 | 822 | 757 |
| 500 | 1,213 | 1,214 | 1,210 | 1,212 | 1,336 | 1,335 | 1,281 | 1,680 | 1,671 | 1,620 |
| 1,000 | 1,630 | 1,663 | 1,641 | 1,664 | 1,559 | 1,554 | 1,441 | 2,000 | 1,995 | 1,893 |
| 2,000 | 2,464 | 2,555 | 2,468 | 2,558 | 2,568 | 2,560 | 2,410 | 3,360 | 3,206 | 3,087 |
| 2,700 | 2,479 | 2,521 | 2,472 | 2,519 | 2,832 | 2,933 | 2,900 | 3,370 | 3,514 | 3,419 |
| 4,000 | 2,852 | 2,932 | 2,878 | 2,989 | 3,087 | 3,195 | 3,452 | 3,502 | 3,723 | 4,029 |
| 8,000 | 3,847 | 4,053 | 3,942 | 4,236 | 3,779 | 3,952 | 4,493 | 4,431 | 4,510 | 5,154 |
| 16,000 | 4,878 | 5,270 | 5,160 | 5,862 | 4,383 | 4,619 | 5,937 | 5,210 | 5,327 | 6,134 |
| 32,000 | 5,521 | 6,032 | 5,933 | 7,002 | 4,903 | 5,188 | 7,276 | 5,663 | 6,259 | 8,380 |
| 60,000 | 5,986 | 6,621 | 6,558 | 7,946 | 5,178 | 5,471 | 8,157 | 5,940 | 6,798 | 9,683 |

## Writing, alone and with several users

Tokens a second. Users together are counted over their whole answers, from the first token of any to the last of all;
"all writing" is five seconds in the middle, while every one of them writes. "Not served": more users than sessions, the
others wait in line.

**2.60 map**

| Tokens a second, 1M of context | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One user, a story | 151.1 | 151.2 | 151.1 | 151.7 | 94.1 | 94.2 | 92.3 | 106.8 | 106.9 | 114.1 |
| One user, a C program | 370.5 | 371.1 | 371.0 | 372.1 | 234.9 | 235.3 | 230.3 | 255.7 | 255.8 | 260.8 |
| One user, an explanation in prose | 226.1 | 226.0 | 225.8 | 227.2 | 135.0 | 135.3 | 133.0 | 160.5 | 160.6 | 155.7 |
| 2 users, a story each | 229.5 | 229.7 | 230.2 | 230.1 | 168.5 | 169.5 | 160.5 | 198.3 | 198.4 | 194.2 |
| 3 users, a story each | 304.7 | 306.2 | 305.9 | 304.4 | 202.4 | 201.3 | 198.9 | 280.2 | 280.2 | 256.9 |
| 4 users, a story each | 351.2 | 351.3 | 351.2 | 351.7 | 206.1 | 205.4 | 204.1 | 351.7 | 348.0 | 313.4 |
| 5 users, a story each | not served | not served | not served | not served | 208.1 | 206.9 | 205.4 | 390.3 | 391.3 | 344.3 |
| 8 users, a story each | not served | not served | not served | not served | 252.6 | 252.6 | not served | 501.4 | 502.4 | 438.3 |
| 10 users, a story each | not served | not served | not served | not served | 266.9 | not served | not served | 554.9 | 549.7 | 479.7 |
| 12 users, a story each | not served | not served | not served | not served | not served | not served | not served | 609.7 | 615.7 | not served |
| 16 users, a story each | not served | not served | not served | not served | not served | not served | not served | 675.9 | 674.3 | not served |
| 18 users, a story each | not served | not served | not served | not served | not served | not served | not served | 689.0 | 691.4 | not served |
| 4 users, a story each, all writing | 360.4 | 359.8 | 359.6 | 361.0 | 213.8 | 214.0 | 212.2 | 398.4 | 398.6 | 352.7 |
| 8 users, a story each, all writing | not served | not served | not served | not served | 253.5 | 255.7 | not served | 544.7 | 544.8 | 475.0 |
| 12 users, a story each, all writing | not served | not served | not served | not served | not served | not served | not served | 674.7 | 671.7 | not served |
| 16 users, a story each, all writing | not served | not served | not served | not served | not served | not served | not served | 728.6 | 736.0 | not served |
| 2 users, a program each | 420.2 | 421.1 | 419.4 | 419.8 | 356.5 | 353.7 | 344.2 | 399.9 | 400.2 | 384.7 |
| 4 users, a program each | 553.2 | 552.3 | 552.5 | 553.7 | 520.1 | 503.4 | 488.8 | 706.3 | 708.5 | 606.7 |
| Three users, a story each, beside a cold prompt of 60K tokens: together | 89.0 | 88.7 | 89.7 | 88.9 | 153.5 | 156.0 | 91.0 | 183.5 | 181.4 | 124.2 |
| The first token of that prompt, s | 16.51 | 14.86 | 15.10 | 12.70 | 25.02 | 21.66 | 9.56 | 18.18 | 16.03 | 8.69 |
| The longest wait between two pieces of text there, ms | 371 | 348 | 370 | 347 | 62 | 69 | 242 | 51 | 70 | 785 |

**3.25 map**

| Tokens a second, 1M of context | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One user, a story | 140.5 | 140.7 | 140.6 | 140.7 | 98.2 | 98.4 | 98.6 | 104.8 | 104.8 | 109.5 |
| One user, a C program | 377.1 | 377.7 | 377.2 | 377.3 | 236.3 | 236.7 | 234.9 | 260.1 | 260.1 | 256.8 |
| One user, an explanation in prose | 222.2 | 222.8 | 222.4 | 222.4 | 142.8 | 142.9 | 142.4 | 156.4 | 156.5 | 149.3 |
| 2 users, a story each | not served | not served | not served | not served | 160.1 | 160.3 | 143.9 | 199.2 | 200.4 | 190.7 |
| 3 users, a story each | not served | not served | not served | not served | not served | not served | not served | 287.3 | 289.6 | 257.8 |
| 4 users, a story each | not served | not served | not served | not served | not served | not served | not served | 344.2 | 345.4 | 315.1 |
| 5 users, a story each | not served | not served | not served | not served | not served | not served | not served | 353.8 | 355.0 | 337.8 |
| 8 users, a story each | not served | not served | not served | not served | not served | not served | not served | 457.8 | 460.0 | 416.9 |
| 10 users, a story each | not served | not served | not served | not served | not served | not served | not served | 509.2 | 505.0 | not served |
| 12 users, a story each | not served | not served | not served | not served | not served | not served | not served | 547.1 | 554.1 | not served |
| 16 users, a story each | not served | not served | not served | not served | not served | not served | not served | 593.3 | not served | not served |
| 4 users, a story each, all writing | not served | not served | not served | not served | not served | not served | not served | 377.6 | 379.1 | 322.1 |
| 8 users, a story each, all writing | not served | not served | not served | not served | not served | not served | not served | 486.8 | 491.2 | 444.9 |
| 12 users, a story each, all writing | not served | not served | not served | not served | not served | not served | not served | 582.8 | 589.6 | not served |
| 16 users, a story each, all writing | not served | not served | not served | not served | not served | not served | not served | 628.2 | not served | not served |
| 2 users, a program each | not served | not served | not served | not served | 356.4 | 356.3 | 302.9 | 402.8 | 401.3 | 370.4 |
| 4 users, a program each | not served | not served | not served | not served | not served | not served | not served | 723.7 | 725.5 | 592.2 |
| Three users, a story each, beside a cold prompt of 60K tokens: together | not served | not served | not served | not served | one user: 58.7 | one user: 59.2 | one user: 49.3 | 191.2 | 185.1 | 121.3 |
| The first token of that prompt, s | not served | not served | not served | not served | one user: 15.27 | one user: 14.43 | one user: 9.61 | 17.52 | 14.88 | 9.10 |
| The longest wait between two pieces of text there, ms | not served | not served | not served | not served | one user: 55 | one user: 57 | one user: 511 | 50 | 70 | 181 |

## The MIA and Fraser benchmarks

MIA asks for JSON-like text, code and prose, from one user and from several at once: tokens a second of each user / of all together. Its
code answer has only 48 tokens, so with several users the reading of their prompts takes a large part of the time.

**2.60 map**

| MIA, tokens a second | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON-like text, 1 user | 418.1 | 412.9 | 414.1 | 414.2 | 251.4 | 251.7 | 246.7 | 285.4 | 284.9 | 290.5 |
| JSON-like text, 2 users | 279.6 / 536.8 | 278.8 / 535.3 | 278.7 / 534.9 | 278.6 / 535.1 | 238.7 / 469.6 | 239.5 / 471.5 | 230.5 / 454.2 | 281.6 / 553.4 | 281.2 / 552.5 | 261.1 / 514.6 |
| JSON-like text, 4 users | 197.6 / 750.3 | 197.0 / 747.9 | 196.8 / 747.5 | 197.0 / 747.8 | 156.8 / 611.5 | 157.2 / 613.3 | 151.4 / 591.6 | 248.1 / 957.5 | 247.6 / 956.4 | 208.8 / 810.8 |
| JSON-like text, 8 users | not served | not served | not served | not served | 83.6 / 659.5 | 83.8 / 660.9 | not served | 140.4 / 1,099.7 | 140.6 / 1,101.6 | 134.3 / 1,053.4 |
| Code, 1 user | 364.9 | 363.8 | 363.6 | 363.5 | 204.9 | 205.1 | 201.0 | 243.0 | 242.7 | 230.3 |
| Code, 2 users | 214.2 / 300.5 | 213.6 / 299.9 | 213.4 / 300.0 | 213.5 / 299.8 | 185.6 / 313.4 | 186.9 / 315.0 | 184.7 / 307.8 | 229.2 / 382.0 | 229.1 / 380.8 | 199.8 / 338.9 |
| Code, 4 users | 128.8 / 373.2 | 128.4 / 371.8 | 128.2 / 371.5 | 128.3 / 371.5 | 137.8 / 446.1 | 138.0 / 447.6 | 134.5 / 442.2 | 205.4 / 639.7 | 204.6 / 639.5 | 160.8 / 519.6 |
| Code, 8 users | not served | not served | not served | not served | 76.2 / 510.0 | 76.0 / 509.2 | not served | 118.6 / 779.0 | 118.5 / 779.5 | 115.5 / 743.5 |
| Prose, 1 user | 224.7 | 224.5 | 224.1 | 224.1 | 134.5 | 134.7 | 132.0 | 160.8 | 160.5 | 155.0 |
| Prose, 2 users | 169.5 / 327.6 | 169.2 / 326.1 | 169.2 / 326.2 | 169.1 / 326.3 | 128.3 / 253.3 | 128.6 / 253.9 | 125.5 / 247.6 | 158.5 / 312.2 | 158.2 / 311.8 | 138.5 / 273.6 |
| Prose, 4 users | 114.8 / 440.8 | 114.4 / 441.8 | 115.9 / 446.3 | 115.8 / 440.4 | 87.1 / 344.6 | 87.3 / 345.5 | 85.1 / 337.5 | 140.6 / 553.6 | 140.7 / 554.0 | 112.2 / 444.1 |
| Prose, 8 users | not served | not served | not served | not served | 55.2 / 438.6 | 55.4 / 439.4 | not served | 96.3 / 759.7 | 96.4 / 761.2 | 84.5 / 669.8 |

**3.25 map**

| MIA, tokens a second | `tp4_fitq2` | `tp4_fitq2_fast` | `tp4_fitq2_pro` | `tp4_fitq2_pro_fast` | `pp4_fitq2` | `pp4_fitq2_fast` | `pp4_fitq2_long` | `pp5_fitq2` | `pp5_fitq2_fast` | `pp5_fitq2_long` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JSON-like text, 1 user | 400.5 | 402.1 | 404.7 | 398.5 | 230.9 | 230.9 | 228.9 | 282.8 | 282.6 | 277.9 |
| JSON-like text, 2 users | not served | not served | not served | not served | 217.8 / 429.6 | 218.4 / 429.6 | 175.4 / 347.1 | 279.8 / 549.9 | 279.5 / 549.1 | 246.4 / 485.9 |
| JSON-like text, 4 users | not served | not served | not served | not served | not served | not served | not served | 252.8 / 974.0 | 252.8 / 975.1 | 196.3 / 762.2 |
| JSON-like text, 8 users | not served | not served | not served | not served | not served | not served | not served | 150.0 / 1,174.1 | 150.3 / 1,175.4 | 127.1 / 996.8 |
| Code, 1 user | 287.6 | 288.9 | 288.5 | 287.4 | 194.1 | 194.9 | 194.6 | 194.1 | 194.0 | 191.6 |
| Code, 2 users | not served | not served | not served | not served | 174.5 / 295.6 | 175.8 / 296.0 | 147.8 / 253.2 | 184.2 / 320.5 | 184.0 / 319.9 | 168.6 / 303.8 |
| Code, 4 users | not served | not served | not served | not served | not served | not served | not served | 166.5 / 549.5 | 166.1 / 547.6 | 136.8 / 457.1 |
| Code, 8 users | not served | not served | not served | not served | not served | not served | not served | 104.4 / 726.7 | 103.9 / 725.4 | 92.2 / 648.9 |
| Prose, 1 user | 222.5 | 223.0 | 222.4 | 222.4 | 142.7 | 142.8 | 142.6 | 156.0 | 155.9 | 149.4 |
| Prose, 2 users | not served | not served | not served | not served | 127.4 / 251.6 | 127.5 / 251.6 | 102.0 / 201.9 | 153.9 / 303.2 | 154.0 / 303.5 | 133.3 / 263.1 |
| Prose, 4 users | not served | not served | not served | not served | not served | not served | not served | 137.9 / 544.1 | 138.0 / 544.4 | 106.8 / 422.0 |
| Prose, 8 users | not served | not served | not served | not served | not served | not served | not served | 97.2 / 769.0 | 97.1 / 768.4 | 83.0 / 656.5 |

Fraser's prompt has about 2,680 tokens, the answer 2,048. Median of five runs, each with another first line; lowest and highest in
brackets.

| Map | Preset | Tokens a second | First token, ms |
| --- | --- | ---: | ---: |
| 2.60 | `tp4_fitq2` | 311.8 (299.9 to 318.2) | 1,056 |
| 2.60 | `tp4_fitq2_fast` | 307.2 (302.4 to 315.8) | 685 |
| 2.60 | `tp4_fitq2_pro` | 306.9 (288.0 to 318.8) | 1,052 |
| 2.60 | `tp4_fitq2_pro_fast` | 312.1 (293.5 to 317.4) | 609 |
| 2.60 | `pp4_fitq2` | 191.7 (186.1 to 196.0) | 1,096 |
| 2.60 | `pp4_fitq2_fast` | 188.5 (181.2 to 197.5) | 946 |
| 2.60 | `pp4_fitq2_long` | 187.0 (184.8 to 194.3) | 897 |
| 2.60 | `pp5_fitq2` | 199.8 (198.2 to 208.0) | 859 |
| 2.60 | `pp5_fitq2_fast` | 202.8 (197.8 to 206.9) | 788 |
| 2.60 | `pp5_fitq2_long` | 214.2 (203.3 to 217.5) | 798 |
| 3.25 | `tp4_fitq2` | 295.4 (281.9 to 305.5) | 1,101 |
| 3.25 | `tp4_fitq2_fast` | 290.9 (287.3 to 310.4) | 1,084 |
| 3.25 | `tp4_fitq2_pro` | 297.2 (291.6 to 301.0) | 1,105 |
| 3.25 | `tp4_fitq2_pro_fast` | 296.1 (290.5 to 301.7) | 1,082 |
| 3.25 | `pp4_fitq2` | 199.8 (190.3 to 201.9) | 985 |
| 3.25 | `pp4_fitq2_fast` | 199.4 (192.5 to 206.7) | 950 |
| 3.25 | `pp4_fitq2_long` | 192.7 (190.4 to 203.0) | 976 |
| 3.25 | `pp5_fitq2` | 202.8 (191.3 to 206.6) | 866 |
| 3.25 | `pp5_fitq2_fast` | 202.1 (199.9 to 209.9) | 785 |
| 3.25 | `pp5_fitq2_long` | 193.8 (188.8 to 202.2) | 828 |

## Quality against the original weights

Every row is measured against the original weights' own logits. KL says how far the chances of the next token move, in
nats a token, lower is closer. "Other first choice" counts the positions where the most likely token is another one than the
original's. NLL is the loss on the reference text, the original's own in brackets.

**54 short prompts with the original's greedy answers ("golden 54")**

| Map | Preset | Mean KL | Same first choice | Other first choice | NLL (original) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2.60 | `tp4_fitq2` | 0.0157 | 97.39 % | 208 of 7,969 | 0.1029 (0.0859) |
| 2.60 | `tp4_fitq2_fast` | 0.0157 | 97.40 % | 207 of 7,969 | 0.1031 (0.0859) |
| 2.60 | `tp4_fitq2_pro` | 0.0157 | 97.39 % | 208 of 7,969 | 0.1029 (0.0859) |
| 2.60 | `tp4_fitq2_pro_fast` | 0.0157 | 97.40 % | 207 of 7,969 | 0.1031 (0.0859) |
| 2.60 | `pp4_fitq2` | 0.0162 | 97.35 % | 211 of 7,969 | 0.1034 (0.0859) |
| 2.60 | `pp4_fitq2_fast` | 0.0162 | 97.35 % | 211 of 7,969 | 0.1034 (0.0859) |
| 2.60 | `pp4_fitq2_long` | 0.0162 | 97.35 % | 211 of 7,969 | 0.1034 (0.0859) |
| 2.60 | `pp5_fitq2` | 0.0145 | 97.64 % | 188 of 7,969 | 0.1004 (0.0859) |
| 2.60 | `pp5_fitq2_fast` | 0.0145 | 97.64 % | 188 of 7,969 | 0.1004 (0.0859) |
| 2.60 | `pp5_fitq2_long` | 0.0161 | 97.25 % | 219 of 7,969 | 0.1037 (0.0859) |
| 3.25 | `tp4_fitq2` | 0.0090 | 97.87 % | 170 of 7,969 | 0.0956 (0.0859) |
| 3.25 | `tp4_fitq2_fast` | 0.0090 | 97.87 % | 170 of 7,969 | 0.0956 (0.0859) |
| 3.25 | `tp4_fitq2_pro` | 0.0090 | 97.87 % | 170 of 7,969 | 0.0956 (0.0859) |
| 3.25 | `tp4_fitq2_pro_fast` | 0.0090 | 97.87 % | 170 of 7,969 | 0.0956 (0.0859) |
| 3.25 | `pp4_fitq2` | 0.0099 | 97.73 % | 181 of 7,969 | 0.0970 (0.0859) |
| 3.25 | `pp4_fitq2_fast` | 0.0099 | 97.73 % | 181 of 7,969 | 0.0970 (0.0859) |
| 3.25 | `pp4_fitq2_long` | 0.0099 | 97.73 % | 181 of 7,969 | 0.0970 (0.0859) |
| 3.25 | `pp5_fitq2` | 0.0098 | 97.64 % | 188 of 7,969 | 0.0971 (0.0859) |
| 3.25 | `pp5_fitq2_fast` | 0.0098 | 97.64 % | 188 of 7,969 | 0.0971 (0.0859) |
| 3.25 | `pp5_fitq2_long` | 0.0098 | 97.74 % | 180 of 7,969 | 0.0968 (0.0859) |

**28 long prompts**

| Map | Preset | Mean KL | Same first choice | Other first choice | NLL (original) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2.60 | `tp4_fitq2` | 0.0544 | 92.44 % | 271 of 3,584 | 0.3603 (0.2969) |
| 2.60 | `tp4_fitq2_fast` | 0.0549 | 92.86 % | 256 of 3,584 | 0.3589 (0.2969) |
| 2.60 | `tp4_fitq2_pro` | 0.0544 | 92.44 % | 271 of 3,584 | 0.3603 (0.2969) |
| 2.60 | `tp4_fitq2_pro_fast` | 0.0554 | 92.66 % | 263 of 3,584 | 0.3586 (0.2969) |
| 2.60 | `pp4_fitq2` | 0.0546 | 92.75 % | 260 of 3,584 | 0.3592 (0.2969) |
| 2.60 | `pp4_fitq2_fast` | 0.0548 | 92.69 % | 262 of 3,584 | 0.3604 (0.2969) |
| 2.60 | `pp4_fitq2_long` | 0.0548 | 92.69 % | 262 of 3,584 | 0.3604 (0.2969) |
| 2.60 | `pp5_fitq2` | 0.0409 | 93.28 % | 241 of 3,584 | 0.3463 (0.2969) |
| 2.60 | `pp5_fitq2_fast` | 0.0415 | 93.00 % | 251 of 3,584 | 0.3476 (0.2969) |
| 2.60 | `pp5_fitq2_long` | 0.0549 | 92.61 % | 265 of 3,584 | 0.3598 (0.2969) |
| 3.25 | `tp4_fitq2` | 0.0269 | 95.26 % | 170 of 3,584 | 0.3284 (0.2969) |
| 3.25 | `tp4_fitq2_fast` | 0.0273 | 94.70 % | 190 of 3,584 | 0.3289 (0.2969) |
| 3.25 | `tp4_fitq2_pro` | 0.0269 | 95.26 % | 170 of 3,584 | 0.3284 (0.2969) |
| 3.25 | `tp4_fitq2_pro_fast` | 0.0272 | 94.78 % | 187 of 3,584 | 0.3290 (0.2969) |
| 3.25 | `pp4_fitq2` | 0.0290 | 94.31 % | 204 of 3,584 | 0.3319 (0.2969) |
| 3.25 | `pp4_fitq2_fast` | 0.0285 | 94.34 % | 203 of 3,584 | 0.3334 (0.2969) |
| 3.25 | `pp4_fitq2_long` | 0.0285 | 94.34 % | 203 of 3,584 | 0.3334 (0.2969) |
| 3.25 | `pp5_fitq2` | 0.0289 | 94.31 % | 204 of 3,584 | 0.3315 (0.2969) |
| 3.25 | `pp5_fitq2_fast` | 0.0286 | 94.67 % | 191 of 3,584 | 0.3333 (0.2969) |
| 3.25 | `pp5_fitq2_long` | 0.0284 | 94.56 % | 195 of 3,584 | 0.3326 (0.2969) |

**54 other long prompts**

| Map | Preset | Mean KL | Same first choice | Other first choice | NLL (original) |
| --- | --- | ---: | ---: | ---: | ---: |
| 2.60 | `tp4_fitq2` | 0.0604 | 92.11 % | 541 of 6,853 | 0.3892 (0.3255) |
| 2.60 | `tp4_fitq2_fast` | 0.0604 | 92.28 % | 529 of 6,853 | 0.3880 (0.3255) |
| 2.60 | `tp4_fitq2_pro` | 0.0604 | 92.11 % | 541 of 6,853 | 0.3892 (0.3255) |
| 2.60 | `tp4_fitq2_pro_fast` | 0.0608 | 92.15 % | 538 of 6,853 | 0.3895 (0.3255) |
| 2.60 | `pp4_fitq2` | 0.0602 | 92.53 % | 512 of 6,853 | 0.3876 (0.3255) |
| 2.60 | `pp4_fitq2_fast` | 0.0614 | 92.19 % | 535 of 6,853 | 0.3892 (0.3255) |
| 2.60 | `pp4_fitq2_long` | 0.0614 | 92.19 % | 535 of 6,853 | 0.3892 (0.3255) |
| 2.60 | `pp5_fitq2` | 0.0474 | 92.95 % | 483 of 6,853 | 0.3764 (0.3255) |
| 2.60 | `pp5_fitq2_fast` | 0.0489 | 92.59 % | 508 of 6,853 | 0.3783 (0.3255) |
| 2.60 | `pp5_fitq2_long` | 0.0617 | 92.02 % | 547 of 6,853 | 0.3895 (0.3255) |
| 3.25 | `tp4_fitq2` | 0.0302 | 94.48 % | 378 of 6,853 | 0.3590 (0.3255) |
| 3.25 | `tp4_fitq2_fast` | 0.0305 | 94.11 % | 404 of 6,853 | 0.3597 (0.3255) |
| 3.25 | `tp4_fitq2_pro` | 0.0302 | 94.48 % | 378 of 6,853 | 0.3590 (0.3255) |
| 3.25 | `tp4_fitq2_pro_fast` | 0.0305 | 94.18 % | 399 of 6,853 | 0.3594 (0.3255) |
| 3.25 | `pp4_fitq2` | 0.0314 | 94.08 % | 406 of 6,853 | 0.3598 (0.3255) |
| 3.25 | `pp4_fitq2_fast` | 0.0322 | 93.99 % | 412 of 6,853 | 0.3620 (0.3255) |
| 3.25 | `pp4_fitq2_long` | 0.0322 | 93.99 % | 412 of 6,853 | 0.3620 (0.3255) |
| 3.25 | `pp5_fitq2` | 0.0313 | 93.99 % | 412 of 6,853 | 0.3598 (0.3255) |
| 3.25 | `pp5_fitq2_fast` | 0.0323 | 93.99 % | 412 of 6,853 | 0.3626 (0.3255) |
| 3.25 | `pp5_fitq2_long` | 0.0322 | 93.93 % | 416 of 6,853 | 0.3621 (0.3255) |

What the tables say:

- **The map decides most of it.** The 3.25 map keeps the original's first choice at about 94 to 95 % of the positions of long
  prompts, the 2.60 map at about 92 to 93 %. On the short prompts both are at 97 % and more.
- **Fast costs little.** Usual and fast lie within 0.002 nats and 0.6 points of each other in every row, sometimes one ahead and
  sometimes the other. Their answers can still differ from each other word by word.
- **On the pipelines short prompts are not touched at all:** the changed arithmetic starts at chunks of 512 rows, so
  `golden 54` is the same to the last digit for usual and fast.
- **`tp4_fitq2_pro` gives the logits of `tp4_fitq2`:** the RTX PRO 6000 only adds up.
- **`pp5_fitq2` with the 2.60 map is closer to the original than the other splits** because the RTX PRO 6000 keeps the original
  weights of eight layers. `pp5_fitq2_long` has no room for them and falls back to the level of the four-card splits.

## How it was measured

The release executable, SHA-256 `be38aacd...`, on 30 December 2026, on 4 × NVIDIA CMP 170HX 64 GB (x16 cap mod only) at 150 W and, where
a preset uses it, 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB at 400 W, PCIe Gen2 x16 for the CMP cards. Nothing else ran
on the cards. The n-gram tables were in memory.

- **Commands:** [BENCHMARK_COMMANDS.md](BENCHMARK_COMMANDS.md) has the full command of the server behind every table.
- **Prompts of every length:** pieces of text no server had read, kept prefixes off, temperature 0, three prompts a
  length in each of two starts of the server. A figure is the mean of the two starts' medians; the two lie at most 3.0 % apart.
- **Writing:** temperature 0, two starts, three for `tp4_fitq2` with the 2.60 map, one for the `_long` scripts. A story and a program have 256 tokens, the explanation
  400. The prompts of 2K, 8K and 60K tokens in the README come from this client; its texts and counts differ from the ones above.
- **MIA and Fraser:** one start each, the server's sampling at temperature 1 where the client names none.
- **Quality:** `anemone capture`, one session, the preset's rows and arithmetic, no drafts, so it judges the
  arithmetic and not a server's schedule.
- No figure is measured on other cards or on narrower PCIe links.

## Credits

The ideas behind fast, the end of a prompt in one joined step and prompt arithmetic without a fixed order, come from
[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX) by Zack ([@ZackO2o](https://github.com/ZackO2o)), an engine in Rust
for the same cards and the same model. Our code is our own; the credit for the ideas is Zack's. The maps are
[Morrowmake](https://github.com/Morrowmake/fitq)'s and [AdrienBrault](https://huggingface.co/AdrienBrault)'s, the model is
[DeepSeek](https://huggingface.co/deepseek-ai)'s. Everybody else is in [CREDITS.md](CREDITS.md).
