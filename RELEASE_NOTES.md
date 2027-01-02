<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Release notes

## v0.0.28.1-beta

2 January 2027. An update of v0.0.28-beta. The work on the cards is unchanged, and so are the answers and the speed after the start.

`anemone replicas` lists, creates, verifies and deletes copies of a model on other local drives:

- **What to copy.** A whole pack, only its n-gram tables (`--parts=engrams`), everything else (`--parts=weights`), or the folder of a
  FITQ 2.0 map. `create`, `list` and `verify` take several models in one command.
- **Where.** Every suitable drive, or those named with `--drives`. `--copies` limits how many.
- **Delete by model, part or drive,** or all copies of all models with `--all_models=1`. It prints a plan and changes nothing until you add `--yes=1`.
  The original is never touched.
- **A start finds the copies by itself,** also of a map folder and of only one part. `--turbo_load=0` turns this off.
- **TP presets with a map** now read the n-gram tables and the weights from different drives when that shares the load better. v0.0.28-beta always
  read the tables from the first drive, so a copy of the pack did not shorten these starts.

[Copies of a model](docs/user/STORAGE_PROFILE.md#copies-of-a-model) has the examples and every option. v0.0.28-beta ignores copies of one part and leaves them in place.

## v0.0.28-beta

On TP4_FITQ2 with [`--prefill_row_owners=1`](docs/models/deepseek_v41_flash/SERVING.md#knob-prefill_row_owners)
the four cards now ask for their n-gram rows together.
While one 8,192-token chunk runs, the engine reads ahead for the next. A new request at the same
position gets its own rows. Packs, maps and the context limit are unchanged.

- **Disk tables.** The default with row owners is four I/O threads per copy. A knob or an enabled storage
  profile still wins. Other placements keep their thread counts.
- **Hosts that refuse io_uring.** Automatic step I/O tries Linux native AIO next, then per-row reads.
  `--engram_io_method=0` is automatic, 1 requires io_uring and 2 requires AIO when step I/O is on.
  `--engram_step_io=0` keeps per-row reads. Startup prints the choice.
- **[Storage profile](docs/user/STORAGE_PROFILE.md).** `anemone autotune PACK --stage=engram` measures
  the available methods, including full 8,192-row chunks. It uses a built-in sample or your `--tokens` files.
  Rerun this stage for older Engram sections. With a map over a pack, the load and Engram stages
  now match the pack that supplies the tables. `storage-report` checks both sections.

First token of a cold prompt of 60,000 tokens on four CMP 170HX cards with the 2.60 map,
`--prefill_row_owners=1` and one drive. Each time is the median of three prompts with prefix reuse off.
The last row used a system call filter that refused io_uring.

| Tables in RAM | v0.0.27-beta, ms (tok/s) | v0.0.28-beta, ms (tok/s) |
| --- | ---: | ---: |
| 100% | 6,666 (9,001) | 6,696 (8,961) |
| 14%, io_uring | 9,125 (6,575) | 6,955 (8,627) |
| 14%, Linux AIO | — | 6,938 (8,648) |

[One, two and three drives](docs/user/STORAGE_PROFILE.md#n-gram-tables-on-nvme) · [Checks](docs/VALIDATION.md#v0028-beta).

## v0.0.27-beta

Prompts are read sooner on TP4_FITQ2: short ones by themselves, long ones with one new switch. The answers are the same in
every bit. Packs, maps and folders are unchanged, and so are the other placements.

### New

- **`--prefill_row_owners=1` reads long prompts in larger chunks that the four cards share out.** Until now all four cards worked
  on every row of a chunk and added up their parts after each product. With the switch a chunk has 8,192 rows, and each
  card computes the attention of its own 2,048 alone; the experts stay spread over the cards. First token of one cold prompt on four
  CMP cards at 150 W with the 2.60 map:

  | Prompt tokens, ms (tok/s) | usual start | with the switch |
  | --- | ---: | ---: |
  | 4,000 | 1,353 (2,955) | 1,374 (2,910) |
  | 8,000 | 1,886 (4,242) | 1,732 (4,618) |
  | 16,000 | 3,033 (5,275) | 2,429 (6,587) |
  | 32,000 | 5,447 (5,875) | 3,944 (8,113) |
  | 60,000 | 9,496 (6,319) | 6,478 (9,262) |

  It is off by default, for these reasons:
  - Short prompts are slower with it than without: 300 tokens 283 ms (1,061 tok/s) in place of 203 ms (1,479 tok/s).
  - It gains only where no one else writes when a chunk begins. Beside a session that writes, a prompt is read in ordinary
    chunks as before.
  - It needs the 2.60 map, four sessions of 1M, chunks of 2,048 rows and four cards without the PRO: the usual start of that map. The 3.25
    map leaves no room for it and refuses it.

  [How it works and when to use it](docs/models/deepseek_v41_flash/SERVING.md#knob-prefill_row_owners).

### Changed

- **Short prompts are read sooner on the usual starts.** Two small steps at a prompt's end that follow each other overlap: the sums
  of one travel between the cards while the cards compute the other. A prompt's very last rows take a step of 32 or 48
  rows in place of several of 8, and some launches of the experts write in fewer pieces. First token of one cold prompt, the
  usual start, v0.0.26-beta and now (measured side by side, with other texts than the first-token tables of the README):

  | Prompt tokens, ms (tok/s) | 2.60 map, v0.0.26-beta | 2.60 map, now | 3.25 map, v0.0.26-beta | 3.25 map, now |
  | --- | ---: | ---: | ---: | ---: |
  | 40 | 53 (750) | 43 (936) | 77 (516) | 43 (937) |
  | 100 | 120 (833) | 110 (910) | 146 (685) | 111 (897) |
  | 200 | 205 (977) | 144 (1,386) | 205 (974) | 146 (1,373) |
  | 300 | 298 (1,007) | 203 (1,479) | 327 (916) | 202 (1,483) |
  | 500 | 279 (1,790) | 254 (1,970) | 325 (1,541) | 271 (1,843) |
  | 700 | 549 (1,275) | 446 (1,569) | 602 (1,162) | 461 (1,517) |
  | 1,000 | 472 (2,117) | 431 (2,320) | 507 (1,971) | 468 (2,138) |
  | 2,000 | 671 (2,981) | 653 (3,061) | 690 (2,899) | 667 (3,000) |
  | 2,700 | 1,035 (2,608) | 941 (2,870) | 1,056 (2,557) | 955 (2,826) |

  The small steps are for a prompt that is alone when its step begins; beside other requests they are the former ones. When
  four prompts of 208 to 256 tokens arrive within a millisecond, the first one taken up is still alone: with the
  2.60 map the mean first token comes after 829 ms in place of 867, the last of the four answers ends after 1,339 ms in place of 1,314,
  and the longest wait between two tokens of an answer is 81 ms in place of 32.

  The overlapping steps are on by default with both maps on four cards, and with the 2.60 map and the PRO. The fast starts and the
  3.25 map with the PRO keep the former steps.

  `--prefill_pairs=0`, `--prefill_thin_tail=0` and `--tp_chunk_kernels=15` give the former steps. The three cost
  226 (2.60 map) or 318 (3.25 map) MiB a card. On the fullest card 979 and 401 MiB stay free, with the 2.60 map and the PRO 383; as many sessions
  fit as before. Sessions that write are as fast as before.

### Checks

- On the cards, this executable beside v0.0.26-beta's with both maps: 24 prompts of 40 to 60,000 tokens, all texts and all 1,188 compared rows
  of logits are the same in every bit, with and without the new switch.
- Conversations of three turns with prefix reuse, prompts with a shared beginning, prompts whose client leaves in the middle, and several prompts together: 39 requests, 856 rows, the same
  texts and bits with v0.0.26-beta, with this version and with the new switch.
- The host tests in four builds, static analysis and lints. What ran and what did not: [docs/VALIDATION.md](docs/VALIDATION.md).

## v0.0.26-beta

Short prompts are read sooner on TP4_FITQ2, with the same answers in every bit. Packs, maps and folders are unchanged,
and so is every other placement.

### Changed

- **A prompt's step of 448 rows runs in two pieces on TP4_FITQ2.** The last steps of a prompt are smaller than the ones
  before. Where one of them has 448 rows, its sums between the cards now travel while the cards work on the other piece,
  256 and 192 rows; before, the cards waited for them. About one prompt length in four has this step: those of at least 448
  tokens whose rest after division by 256 is 192 or more, such as 500, 1,000 and 2,000 tokens, and not 2,700, 8,000 or
  60,000. First token of one cold prompt on four CMP cards at 150 W, v0.0.24-beta and now:

  | Prompt tokens, ms (tok/s) | 2.60 map, before | 2.60 map, now | 3.25 map, before | 3.25 map, now |
  | --- | ---: | ---: | ---: | ---: |
  | 500 | 373 (1,342) | 293 (1,707) | 412 (1,213) | 338 (1,479) |
  | 1,000 | 577 (1,733) | 496 (2,017) | 613 (1,630) | 535 (1,868) |
  | 2,000 | 794 (2,519) | 709 (2,821) | 812 (2,464) | 737 (2,715) |

  Beside three writers on the 2.60 map, a prompt of 2,000 tokens has its first token after 1,013 ms (1,988 tok/s) in place of
  1,153 ms (1,747 tok/s), and the three write 191.0 tok/s together in place of 183.0. One to four users without a prompt
  beside them write as fast as before.
- It is the default. `--tp_split_least_rows=512` runs the step whole, as before. It belongs to the settings for several users, which a
  start of TP4_FITQ2 takes by itself; `--concurrency=single` runs the step whole. It costs 16 to 20 MiB a card. It is not used with the PRO
  (`--tp_sum_card`), with `--exactness=fast`, with `--tp_index_key_shares=1`, for a prompt with images or with layers of original
  weights; these starts are as fast as before.
  On four cards the usual start is now sooner than fast at 1,000 and 2,000 tokens, with the 3.25 map at 500 too
  ([what fast gives](docs/PRESETS.md#what-fast-switches)).

### Checks

- On the cards, the new default beside `--tp_split_least_rows=512` in the same program: every logit is the same in every bit, with both maps, on the
  54 short prompts, the 28 long ones and the 54 others, and on 32 prompts of 16 lengths from 40 to 4,600 tokens, 24 of which use the step.
- The host tests, static analysis and lints. What ran and what did not: [docs/VALIDATION.md](docs/VALIDATION.md).

## v0.0.25-beta

The tested and completed form of `v0.0.25-beta-untested`, which it replaces. It holds the first changes sent by users;
[thank you](README.md#contributions-by-users). The GPU code is that of v0.0.24-beta, in every file, so its speed tables
stand. Packs, maps and folders are unchanged.

### New

- **`--model_alias` takes several names**, separated by commas: `--model_alias=anemone,default`. `/v1/models` lists each,
  and a request may give any of them on every endpoint, `/v1/messages` included, which took only `anemone` before and now
  answers with the name it was asked by. Metrics report the first alias, live statistics the name each request gave. By
  [cibernox](https://github.com/cibernox) (#1), completed here.
  The list is checked before the model is loaded, and the message says what is wrong: an empty name, one of more than 63
  bytes, one twice, a control character, bytes that are not UTF-8, a space at either end, more than 32 names. An alias
  that is the model's own name is listed once. A name that itself holds a comma is now two names.
- **`GET /load`** answers `{"server_load": N}`, the requests in flight, for a router in front of several servers. With a
  key file it needs a key. By [snoby](https://github.com/snoby) (#4).
- **`POST /v1/chat/completions/render`** answers with the token ids of a request's prompt, for a router that knows which
  server holds which prefix. It is off by default; `--chat_render=1` turns it on. Every open stream waits while a prompt
  is encoded: 76 ms (1,214,000 tok/s) for 92,290 tokens. What the server would refuse as a request it refuses here too.
  By [snoby](https://github.com/snoby) (#4).
- **Builds for processors without AVX-512:** `make HOST_ARCHITECTURE=x86-64-v3 release`, or the same variable in the
  environment; `CC` and `CUDA_DIRECTORY` work in the same two ways. [BUILD.md](BUILD.md#processors-other-than-zen-4) has
  the commands. By [snoby](https://github.com/snoby) (#5), completed here:
  - A build folder remembers its compiler, processor and test defines. A changed one compiles the C files again; before,
    objects of two processors could end in one program.
  - Before anything else runs, the program compares the processor with the 28 instruction sets that its code may use, and
    names those that its build has and the processor lacks. That check is itself compiled for any x86-64 processor.
  - `anemone --version` also prints the processor and the compiler of the build.

### Changed

- **TP4_FITQ2 with the 3.25 map writes faster for its one session.** Where one session of 1M is all that fits, the start
  now takes the settings for several users. Measured on 30 December 2026 with a build of this change alone, one user,
  before and after: story 104.7 and 140.9 tok/s, code 325.2 and 378.4, prose 163.0 and 223.1. Prompts take a little
  longer: 2,000 tokens 788 ms (2,537 tok/s) and 818 ms (2,446 tok/s), 8,000 tokens 1,923 ms (4,161 tok/s) and 2,068 ms
  (3,868 tok/s), 60,000 tokens 9,990 ms (6,006 tok/s) and 10,013 ms (5,992 tok/s). Answers can differ from before: the
  first choice was that of the original weights at 95.45 % and 95.26 % of the places on 28 long prompts.
  `--concurrency=balanced` gives the former settings.
- **`--exactness=fast` starts on TP4_FITQ2 with the 3.25 map** without further words: it takes the chunk of 4,096 or 2,048
  rows that holds more sessions.
- **A start that hangs says where.** While the weights are loaded, a call of the card driver that has not returned for
  `--driver_call_limit_seconds` (120) is named on stderr with its card, again at each further limit; the start goes on
  waiting. On the pipelines (PP5, PP4) the load also says when it begins to read and, every 30 seconds, how much has
  arrived. This does not mend the hang at a second start reported in #3; it is there to find it.
- **The watch on driver calls is harder to fool.** It ends a server whose card hangs. In v0.0.24-beta a call that began
  just as the watch looked could be given the time of the call before it, in the rarest case enough to end a healthy
  server; each call now has a number of its own. A log that takes no more lines, or a service manager that starts the
  server with SIGALRM ignored or blocked, no longer keeps a hung server alive.
- **Smaller repairs of the server:** a client that reads slowly has the whole 30 seconds since the last byte it took;
  methods are read by their exact letters (`get` is refused); a refused `HEAD` has no body.
- The help texts of `--engram_step_io`, `--fitq2_dense` and `--fitq2_tables` name PP4_FITQ2.

### Checks

- On the cards, beside v0.0.24-beta: six answers at temperature 0 are the same on PP5 with the original weights and on
  TP4_FITQ2 with the 2.60 map, and on TP4_FITQ2 with the 3.25 map and `--concurrency=balanced`. PP4_FITQ2 with
  `--engram_ram_percent=60` started three times in a row and gave the same answers each time.
- On the cards, the changed parts: each name of a list on every endpoint, `/load` and the render beside open streams, the
  statistics and metrics, and the `x86-64-v3` build, whose answers are those of the `znver4` build.
- Speed beside v0.0.24-beta on PP5 and on TP4_FITQ2 with the 2.60 map: level, for one user's story, code and prose and
  for cold prompts of 2,000, 8,000 and 60,000 tokens.
- The whole of `make check`: the host tests in four builds, the Python tests, the static analysis and the lints. Not run:
  the stability runs, the comparison of the logits with v0.0.24-beta's, and `make card_tests`. Commands and figures:
  [docs/VALIDATION.md](docs/VALIDATION.md).

## v0.0.24-beta

Anemone v0.0.24-beta reads prompts faster on four CMP 170HX cards with a FITQ 2.0 folder (TP4_FITQ2). An RTX PRO 6000
beside them can now help with a prompt, and an optional fast setting shortens the wait again. Writing speed is level
or a little better. A server that keeps part of the n-gram tables on a drive starts again on the pipelines. Packs, maps and folders are unchanged and need no new download. "The 2.60 map" is
[Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw),
"the 3.25 map"
[AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw).

Time to the first token of one cold prompt on TP4_FITQ2, 2.60 map, 1M context:

| Prompt tokens | v0.0.23-beta | Four cards, default | Five cards, same answers | Five cards, `--exactness=fast` |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 376 ms (1,330 tok/s) | 375 ms (1,333 tok/s) | 374 ms (1,337 tok/s) | 226 ms (2,212 tok/s) |
| 2,000 | 796 ms (2,513 tok/s) | 796 ms (2,513 tok/s) | 792 ms (2,525 tok/s) | 470 ms (4,255 tok/s) |
| 8,000 | 2,143 ms (3,733 tok/s) | 1,995 ms (4,010 tok/s) | 1,975 ms (4,051 tok/s) | 1,053 ms (7,597 tok/s) |
| 60,000 | 11,309 ms (5,306 tok/s) | 9,707 ms (6,181 tok/s) | 8,584 ms (6,990 tok/s) | 6,048 ms (9,920 tok/s) |

### New in v0.0.24-beta: a fifth card for prompts, and a fast setting

Both are off by default and are for TP4_FITQ2.
[USAGE.md](docs/USAGE.md#four-cmp-170hx-and-an-rtx-pro-6000-the-fastest-start) has the two start commands with their
speed, memory and quality.

- **`--tp_sum_card=N` lets an RTX PRO 6000 help read prompts, with the same answers.** Give its visible number. It
  adds the four cards' partial results in the first 20 layers and does the small work between them. The option also
  sets what it needs: 4,096 rows a chunk and the settings for several users. Four sessions of 1M still fit. The card
  must be free. The answers are those of four cards with these settings. The 2.60 map's default start reads 2,048 rows a
  chunk and gave the same logits on our 28 long prompts; the 3.25 map's default start has other settings.
- **`--exactness=fast` on TP4_FITQ2 changes answers a little and reads prompts much faster.** It reads the end of a
  prompt in one step (`--prefill_join_tail=3`) and uses faster arithmetic for prompts (`--prefill_fast_math`, 61 with
  the fifth card and 49 without). On five cards it stayed inside our limit against the original weights on chat
  prompts, prose, code and technical texts from 400 to 31,000 tokens (the long chat prompts ran with 29 in place of 61,
  without one packed form of sums). On four cards the averages are about the same,
  but the test did not settle it.
- The joined last step and the faster arithmetic follow ideas of Zack's engine
  [MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX),
  [thanked below](#thanks-to-zack-and-monaizi-170hx).
- `--wide_rows=4096` on TP4_FITQ2 reads a lone prompt in larger chunks. 28 long prompts gave the same logits as at
  2,048 rows, in every bit. A prompt of another length can end in other steps, so a text can still differ.

### Thanks to Zack and MoNaiZi-170HX

This release owes a great deal to Zack ([@ZackO2o](https://github.com/ZackO2o)), the author of
[MoNaiZi-170HX](https://github.com/ZackO2o/MoNaiZi-170HX), an inference engine written in Rust for modified CMP 170HX
cards and for this same model. We read its source and ran a build of it, adapted to our cards, beside Anemone. It read
prompts much faster than v0.0.23-beta did. That showed us how much time a prompt could still save, and the prompt work
of this release started there. Three parts follow ideas we learned from it:

- **The joined last step** (`--prefill_join_tail`): a short prompt, or the end of a long one, goes through all layers in
  one step.
- **Prompt arithmetic without a fixed order** (`--prefill_fast_math`): sums and attention in fewer passes over the data.
- **Larger prompt chunks** (`--wide_rows=4096`): its much larger chunks showed how much of a long prompt's time hangs on
  the chunk size.

Measuring the two engines step by step also led us to the parts of our own kernels that were slow, and several of the
new defaults below come from that. The code in Anemone is our own and none of theirs was copied; any fault in it is
ours. Thank you, Zack, for building it and for publishing it. If you run these cards, have a look at their project.

### Changed in v0.0.24-beta

Every new default has a value that gives v0.0.23-beta's form back. The bits of an answer are the same either way, except
where the 3.25 map now gets larger prompt chunks (below).

- **TP4_FITQ2 has four new defaults for prompts:** `--prompt_products=25` (was 0), `--fitq2_fast=239` (was 111),
  `--tp_chunk_kernels=15` (was 7) and `--tp_engram_split=1` (was 0). A cold prompt of 60K tokens took 9.84 s (6,098 tok/s) in place
  of 10.28 s (5,837) in our comparison, and one to four users wrote 1 to 3 % faster. The pipelines keep their defaults,
  because several users on PP5_FITQ2 lost speed with these.
- **TP4_FITQ2 scores the experts of a lone prompt's chunk on every card** (`--tp_router_gather_rows=2048`, was 1,024).
  The scores no longer travel between the cards: 60K tokens in 10.12 s (5,929 tok/s) in place of 11.21 s (5,352).
- **TP4_FITQ2 with the 3.25 map reads prompts in chunks of 2,048 rows at 1M, 1,024 before.** This version's programs need
  less memory, so the larger chunk fits beside the one session, with about 410 MiB free on the fullest card. A cold
  prompt of 60K tokens is read at 5,987 tok/s in place of 4,595, one of 2K at 2,533 in place of 1,951. An answer
  behind a long prompt can differ from v0.0.23-beta's there; at 2,048 rows the distance from the original weights is
  0.0272 on 28 long prompts, the figure of v0.0.22-beta's notes.
  `--wide_rows=1024` gives the former chunk.
- **For one user of the 3.25 map on four cards, start with `--concurrency=multiple --wide_rows=2048`.** A story then comes
  at 140.5 tok/s in place of 104.4 and a program at 377.1 in place of 324.2, and prompts are read about as fast. This is
  advice, not a new default; the texts can differ from the default start's.
- **PP5 and PP5_FITQ2 end a prompt of 1,024 to 2,048 tokens sooner** (`--prefill_taper=1` on a serve with shared
  chunks and `--wide_rows=1024`). At 2,000 tokens the first token comes after 669 ms (2,990 tok/s) in place of 699 (2,861) on PP5, and after
  609 (3,284) in place of 632 (3,165) on PP5_FITQ2.
- **A server on four CMP cards survives being stopped for a while.** On the TP splits a card gave up after about
  3.5 seconds without another one, so a server paused for longer (a stopped process, a paused container) could fail
  with `CUDA_ERROR_LAUNCH_FAILED`, most easily while it read prompts. v0.0.23-beta failed at the 6th stop of six
  seconds in our test; this version took 146 of them without a fault. The cards now wait about 70 seconds.
- **PP5, PP5_FITQ2 and PP4_FITQ2 start again when part of the n-gram tables stays on a drive** (`--engram_ram_percent`
  below 100, or a host whose memory does not hold them). The server ended with `the step "start the decode lane's
  pipeline" failed: busy`, because it kept 9 records for steps that read from a drive and its two pipelines need 12. It
  now keeps 18, enough for the deepest pipelines. We saw the fault in v0.0.21-beta and v0.0.23-beta. On those versions
  `--pipeline_steps=3` gets a server started. Our tests had kept the whole tables in memory; the release check now has
  runs with 60 % and with none of them there. Thanks to the user who reported this with its cause.
- **A pause of an elastic session with a host copy opens no file,** so a full file table can no longer end a user's
  answer there.
- **A FITQ 2.0 folder may hold the routed experts alone.** The rest comes from the original pack. An incomplete folder
  is refused, and the start names what is missing.

### New in v0.0.24-beta, off by default

- `--prefill_shared_chunks=1` on TP4_FITQ2: prompts of one length read in the same chunks.
- `--batch_verifiers` up to 16 on TP4_FITQ2 with `--batch_draft_rows=1 --tp_draft_layers=1`: up to sixteen users in
  one writing step.
- `--session_host_copy=2` on TP4_FITQ2 with an elastic pool: every session's first memory is ready from the start,
  about 1 GiB a card. With four users the longest wait between two tokens was 31 ms in place of 108.
- `--prefill_join_tail=1` and `2` on TP4_FITQ2 at 2,048 rows: a short lone prompt in fewer steps. Answers can change.
- `tools/measure/speed_table.py` measures a running server the way the README's speed table does. It needs only
  Python; for several users the server must count its tokens at `/metrics` (`--metrics=1` on Anemone).

### Limits of v0.0.24-beta

- **The fifth card helps prompts, not writing.** Each user's words come from the four CMP cards at the same speed.
- **`--exactness=fast` moves code most:** the distance from the original weights on long code texts goes from 0.00842
  to 0.00909. Leave it off where answers must repeat those of the default start.
- **The joined last step needs a lone cold prompt.** Beside other users, with images or with a kept prefix a prompt
  takes the ordinary steps.
- **The fast setting leaves little free memory:** 472 MiB on the fullest CMP card with four sessions of 1M.
- **TP4_FITQ2 with the 3.25 map holds one session of 1M,** and `--exactness=fast` alone does not start there; the
  refusal names the words that do. On four cards: `--exactness=fast --wide_rows=2048 --prefill_join_tail=0
  --prefill_fast_math=17`. With the fifth card: `--tp_sum_card=N --wide_rows=2048`, and `--exactness=fast` beside it.
  The distance from the original weights stayed about the same: 0.0272 usual, 0.0267 and 0.0266 fast on 28 long prompts.
- The help texts of `--engram_step_io`, `--fitq2_dense` and `--fitq2_tables` leave out PP4_FITQ2. It takes all three as
  PP5_FITQ2 does.
- The limits of v0.0.23-beta below stay.

### Release check of v0.0.24-beta

[VALIDATION.md](docs/VALIDATION.md#v0024-beta) has the whole list. In short, for the release executable:

- `make check` passed: 252 host programs in each of four builds, all the first time, 20 python test programs, the lints
  and the audit of 162 CUDA modules.
- The logits are those of the releases before in every bit on PP5, TP4_EXL3, PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2, on 54
  short prompts and, on PP5_FITQ2 and TP4_FITQ2, on 28 long ones.
- Stability runs at 1M with mixed users: no request failed, on PP5 (941 requests), TP4_FITQ2 (402 with the 2.60
  map, 290 and 307 with the 3.25 map's two starts above) and PP4_FITQ2 with 60 % of the n-gram tables in memory (167).
  The build before it, with the same GPU code, ran the other splits, the fifth card and the fast setting.
- No row of the speed table is more than 1.5 % slower than v0.0.23-beta's.

## v0.0.23-beta

Anemone v0.0.23-beta is faster for several users: on PP5_FITQ2, where a weak draft leaves a user without one for two
rounds in place of seven, and beside a prompt on plain PP5 and TP4_FITQ2. It runs a FITQ 2.0 folder on four CMP 170HX
alone in a pipeline, PP4_FITQ2, and mends the faults that v0.0.22-beta's notes named. Packs, maps and folders are
unchanged and need no new download. The speeds of the release executable beside v0.0.22-beta's are in the
[README](https://github.com/anoane/anemone/blob/v0.0.23-beta/README.md#pp5-and-the-map-splits-on-checkpoint-1214-v0023-beta), several users now counted in two ways. "The
2.60 map" is
[Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw),
"the 3.25 map"
[AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw).

**A correction:** the speed table in v0.0.22-beta's README said that TP4_FITQ2 with the 3.25 map read prompts in
chunks of 2,048 rows. It ran 1,024, because the wider chunk leaves no room for a session of 1M on these cards. The
speeds of that column were right.

### Changed in v0.0.23-beta

Every new default has a knob that gives v0.0.22-beta's form back; the bits of an answer are the same either way.

- **Several users who write stories on PP5_FITQ2 get more tokens a second** (`--draft_probe_rounds=3`, 8 in
  v0.0.22-beta). All together, v0.0.22-beta in brackets: 4, 8, 16 and 18 users 351.6 (289.9), 502.1 (393.3), 673.5
  (521.7) and 686.5 (530.4) tok/s with the 2.60 map, 4, 8 and 16 users 345.7 (281.1), 460.2 (396.8) and 601.7 (520.7)
  with the 3.25 map. The gain is this large because v0.0.22-beta had two states: after one weak draft a user went seven
  rounds without any, now two, and whether one of 4 or 8 users stayed there hung on their first rounds;
  `--draft_probe_rounds=8` is the way back. One user's prose and 8 users with code are as fast with 3 as with 8. The
  gain is PP5_FITQ2's: PP4_FITQ2 has the same default and is as fast with either. The tokens are the same.
  `--concurrency=single` keeps 8.
- **PP5_FITQ2 reads short prompts beside long ones in more than one chunk a turn.** `--prefill_mixed_chunks=2` is its
  serve's default, 1 in v0.0.22-beta: a prompt of three chunks or more takes up to eight a turn beside one with over
  four times its rows left. The long prompt's first token comes later for it. The bits are the same, and
  `--prefill_mixed_chunks=1` gives the former turns. Plain PP5 keeps 1.
- **Answers beside a prompt run faster on plain PP5.** Its serve lets five of the users' steps fly while a prompt is
  read, as PP5_FITQ2 does (`--decode_lane=5`, 2 in v0.0.22-beta). Three users beside a cold prompt of 60K tokens write
  158.2 (117.9) tok/s together, v0.0.22-beta in brackets, and the prompt's first token comes later for it, after 16.75 s
  (14.82), the more so the more users write. `--decode_lane=2` gives the former steps, and `--focus=prefill` and
  `ttft` keep them.
- **Long prompts on plain PP5 and TP4_FITQ2 take the index scan's kernels for spans** (`--index_span_kernels=1`, so
  far PP5_FITQ2's alone), with the same bits. 0 gives the former kernels.
- **TP4_FITQ2 has kernels of its own for a card's share of a prompt's chunk** (`--tp_chunk_kernels=7`, a sum of bits: 1
  the attention core, 2 the experts, 4 the small products and the router), with the same bits. 0 gives v0.0.22-beta's
  launches.
- **A decode step of 8 rows runs by kernels of its shapes on PP5, PP5_FITQ2 and PP4_FITQ2** (`--step_shell_kernels=32`,
  0 in v0.0.22-beta), with the same bits. 0 gives the general kernels back.
- **TP4_FITQ2 gives answers 30 % of the time while it reads a prompt,** 22 % in v0.0.22-beta, in its set for several
  users (`--prefill_decode_share=30`). Same bits. Three users beside a cold prompt of
  60K tokens write 88.6 (64.5) tok/s together with the 2.60 map; its first token comes later, after
  16.92 s (15.94). `--prefill_decode_share=22` gives the former share back.
  `--focus=prefill` and `ttft` keep 22; 40 is the next step for the users.
- **Only PP5_FITQ2 and TP4_FITQ2 accept `--fitq2_original_from`.** Remove this option from commands for every other
  placement, including plain PP5. An explicit `--fitq2_original_from=40` on those placements now stops startup.

### Fixed in v0.0.23-beta

- **PP5_FITQ2 shared no steps on a server with more than 32 session slots,** as with shorter contexts: every user had a
  step of their own, and the start said so. Now such a server shares them too, in both queues. BATCH keeps its limit of
  32 slots.
- **PP5_FITQ2 and TP4_FITQ2 did not start with `--model_dir` where that folder holds `original.anemone`.** They ended at
  "open the copies". They now read the pack from there.
- **Behind a card's failure every running answer ends as failed.** With the decode lane, an answer whose last step was
  in flight there could still end as if nothing had happened.
- **The receipt of a FITQ 2.0 folder's check** was not kept for a user without a `~/.config` folder, so every start
  checked the folder again. The folder is made now.
- **The RTX PRO 6000's FITQ 2.0 chunk kernels** read factors of rows that a product does not have, and two threads
  copied the same 16 bytes of a row's codes. The held form, which no default start uses there, read the codes of such
  rows too. None of it changed a bit of an answer in our tests; all of it is gone.
- **The five-card splits put the RTX PRO 6000 last with `load` and `--axes=off` too.** Before, these took the cards in
  PCI order, right only where the PRO is the last card.
- **A user's requests can pass one that waits for its session to be loaded,** with `--queue_pass_loads=1` and
  `--cache_scope=0`. v0.0.22-beta held all later requests of that user back, and so does the default still.
- **The start names choices without effect:** `--pair_max_users` and `--pair_draft_top1` where no queue can share a
  step, and the bits of `--step_shell_kernels` that find none to act on. `anemone help axes` marks the words that hold for
  serve alone, and `anemone serve --help-scheduling` and the manuals state the defaults of the chunk caps, the prompt
  order and the pipeline's depth as the splits have them.

### New in v0.0.23-beta: PP4_FITQ2, four CMP cards in a pipeline

`--placement=pp4_fitq2` runs a FITQ 2.0 folder of checkpoint 1214 on four CMP 170HX 64 GB cards in a pipeline, without
the RTX PRO 6000: PP5_FITQ2's defaults, all 40 layers' routed experts from the folder, a layout of its own by the
folder's bits a weight, and the four cards found by themselves. With the 2.60 bpw folder it holds 10 sessions of 1M,
with the 3.25 bpw one 2. Before, this took `--placement=pp5_fitq2` with `--card_order` and a `--layout`, which still
works. No other split's start changes. R&D, opt-in and lossy, as the other FITQ 2.0 splits.

**PP5, PP5_A4NX and PP5_FITQ2 find the RTX PRO 6000 in any slot.** Without `--card_order`, on a machine of exactly four
class-80 cards and one class-120 card, they take the four in PCI order and the class-120 card last. Before, they took
`0,1,3,4,2` on every machine, right only where the PRO is the third card, and with `load` or `--axes=off` the PCI order.
Any other five cards keep those orders. The splits of four class-80 cards (`pp4_fitq2`, the TP4 map splits) refuse a
`--card_order` with a card of another class and name the cards that fit.

### New in v0.0.23-beta, off by default

Trials for servers with several users. Each gives the same bits as without it, and none has shown a clear gain for
several users yet: leave them off unless you want to measure them. A split that does not have one refuses it by name.

- `--pair_target_rows=16` on PP5_FITQ2: a step that three or four users share may check up to 16 rows, not 8. It needs
  `--cmp_order=reference`, which that split's serve has.
- `--lane_more_steps_from=N` on PP5, PP5_A4NX and PP5_FITQ2: from N users who write answers on, one step more of theirs
  is in flight while a prompt is read. The prompt's first token comes later.
- `--prefill_chat_turns=1` on PP5 and PP5_FITQ2: of several kept chats that go on, the one with the fewest rows left is
  read first.
- `--core_row_blocks=4` on PP5, PP5_A4NX and PP5_FITQ2: fewer launches in the attention core of a prompt's chunk beside
  users who write.
- `--draft_lone_rounds=1` on the same three: with `--draft_policy=1` a user alone gets rounds in several steps too
  (`--draft_round_steps`). One user's stories gain on PP5_FITQ2 with the 2.60 bpw folder and
  `--draft_lone_rounds=1 --draft_round_steps=2`. `--concurrency=single` already cuts a lone user's rounds in its own way.
- `--prefill_focus_share=1` on TP4_FITQ2: the decoders' share of the time beside a prompt follows `--focus`, 60 percent
  with decode, 22 with prefill and else 40. A given `--prefill_decode_share` wins.
- `--queue_pass_loads=1` on every split, with `--cache_scope=0`: while one named session of a user loads its snapshot,
  another of the same user may start. The turns of one session keep their order.

### Limits of v0.0.23-beta

- **PP4_FITQ2 with the 3.25 map holds two sessions of 1M on cards of 64 GB.** For more users take the 2.60 map there, or
  PP5_FITQ2. For its two users the README's table starts it with `--concurrency=single --wide_rows=2048`.
- **PP4_FITQ2's quality is measured on golden 54 alone,** not on long prompts: KL 0.0162 nats a token against the
  original weights with the 2.60 map, as PP5_FITQ2 with all 40 layers from that folder (0.0161), and 0.0099 with the
  3.25 map, where PP5_FITQ2 and TP4_FITQ2 gave 0.0098 and 0.0095.
- **TP4_FITQ2 with the 3.25 map holds one session of 1M** and serves its users one after the other.
- **Answers held to JSON in shared steps of 16 rows** (`--pair_target_rows=16`) are checked by host tests alone, not on
  cards.
- **The longest wait between two tokens grows on PP5_FITQ2 with the 3.25 map:** 95 ms with 12 users and 143 ms with 16
  (86 and 130 in v0.0.22-beta).
- **More users beside a prompt make its first token later,** since this release on plain PP5 and TP4_FITQ2 too.
  `--focus=ttft` and `--focus=prefill` choose the prompt.
- **TP4_FITQ2 has no exact recipe,** refuses `--decode_lane`, and refuses `--exl3_expert_rotation=1` and `2`. Its costs
  of the BATCH programs of 32 and 48 rows are estimates; a step takes these from five sessions on.
- **Shared steps are the FITQ 2.0 pipelines' alone,** PP5_FITQ2 and PP4_FITQ2. PP5 and PP5_A4NX take the same options,
  but they are not measured there and stay off.
- **On long prompts the 2.60 map is farther from the original weights** than the published 3.0-bit FITQ 1.0 maps
  ([v0.0.21-beta's table](#new-in-v0021-beta)).
- **Limits of earlier releases that stay:** a TP4 server stopped for more than about 2 seconds in the middle of a step
  can end with a device error; a card that hangs while PP5 reads a prompt of several chunks can leave the open answers
  without their error; and those that v0.0.20-beta's notes keep.

### Release check of v0.0.23-beta

The release executable (SHA-256 `caaf100426b3f3cae94aa43d45e9410ccf6bcfa432397ca43f27aff4e34936d6`, source
`9a10547ec45fc77592afa43a30ec61b3f21db827`, which prints `Anemone v0.0.23-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU).

- **CPU:** the whole `make check` at that source: 252 host programs in each of the release, debug, thread and profile
  builds, 19 python test programs, the lints, 1,194 header compilations, cppcheck and clang-tidy, the second model's
  build and the audit of 155 CUDA modules. All 1,008 runs of the host programs passed the first time.
- **GPU, bits:** the release executable gives the logits of the releases before in every bit, one session at a time.
  Golden 54 (54 cases, 7,969 positions) on PP5, TP4_EXL3, PP5_FITQ2 and TP4_FITQ2 with the 2.60 map, against
  v0.0.21-beta's executable. The 28 long prompts (3,584 positions) on PP5_FITQ2 and TP4_FITQ2 with the 2.60 map, against
  v0.0.21-beta's logits, and with the 3.25 map, against v0.0.22-beta's kernels. Golden 54 on PP4_FITQ2 with the 2.60
  map, against v0.0.22-beta's executable with the same layout by hand. These runs hold the kernels, not a server's
  defaults, which they do not reach. Development builds with the same kernels that write out each logit give the same
  bits with and without the new kernels for long prompts and for steps of 8 rows, and for one user whom others join and
  leave ([VALIDATION.md](docs/VALIDATION.md)).
- **Speed:** the release executable against v0.0.22-beta's on 29 December 2026, in turns, two starts each (three on
  TP4_FITQ2 with the 2.60 map), nothing else running; README has the table, v0.0.22-beta's figures in brackets. TP4_EXL3
  did not change: every row within 0.6 %, with four sessions of 524,288 tokens within 1.0 %. Several users gained on
  PP5_FITQ2: 16 with the 2.60 map 673.5 tok/s (521.7), with the 3.25 map 601.7 (520.7). Two rows are slower, the first
  token of a cold 60K prompt beside three users: 16.75 s (14.82) on plain PP5, 16.92 s (15.94) on TP4_FITQ2 with the
  2.60 map. Those three get 158.2 tok/s (117.9) and 88.6 (64.5) meanwhile.
- **Stability at 1M, mixed users, the release executable:** plain PP5, six sessions, 10.5 minutes and 901 requests;
  PP5_FITQ2 with the 3.25 map, 16 sessions, 10.2 minutes and 643 requests; PP4_FITQ2 with the 2.60 map, 10 sessions, 7.6
  minutes and 250 requests; TP4_FITQ2 with the 2.60 map, four sessions, 7.5 minutes and 393 requests. No request failed,
  and every compared text was the same. In two more starts of plain PP5, short prompts came 140 times each beside one
  user's long answers, which is where the fault that v0.0.22-beta mended could strike: every answer was the one its
  prompt gets alone.

## v0.0.22-beta

Anemone v0.0.22-beta is about several users at once on the FITQ 2.0 splits, and about FITQ 2.0 folders of other widths
than v0.0.21-beta's. It also mends a fault of plain PP5 servers that could put a wrong token into an answer
([below](#fixed-in-v0022-beta)): if you run PP5 with v0.0.16-beta to v0.0.21-beta, update, or add
`--draft_round_steps=1`. Packs, maps and folders are unchanged and need no new download. The release executable's speeds
beside v0.0.21-beta's are in [that release's README](https://github.com/anoane/anemone/blob/v0.0.22-beta/README.md#pp5-and-the-map-splits-on-checkpoint-1214-v0022-beta).

Two maps of checkpoint 1214 stand behind the figures here: "the 2.60 map" is
[Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw),
"the 3.25 map"
[AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw).
Unless a line says otherwise, a pair of speeds comes from development executables of 28 December 2026: 1M of context, as
many sessions as fit, temperature 0, two starts an arm, every compared text the same, while other work ran on the
machine. Compare the two figures of a pair only; the README's are the release's.

### New in v0.0.22-beta

- **The 3.25 map on PP5_FITQ2.** All 40 layers of routed experts come from the folder and 16 sessions of 1M fit. The
  split chooses this by itself: `--fitq2_original_from`'s default is now 40 with a folder whose matrices hold 3 bits a
  weight or more, and stays 32 below that; the start names it, and a value given wins. A start needs the manifest and
  files 4 to 55 of the folder (219.2 GB), with `--fitq2_dense` also files 1 to 3 (226.3 GB in all). TP4_FITQ2 holds one
  session of 1M with this map: for several users take PP5_FITQ2. Against the original weights' logits, KL in nats a
  token and the share of positions with the same first choice, the 2.60 map's values of v0.0.21-beta beside them:

  | Weights | Golden 54 (7,969 positions): KL, top-1 | 28 long prompts (3,584 positions): KL, top-1 |
  |---|---:|---:|
  | PP5_FITQ2, 3.25 map, all 40 layers | 0.0098, 97.64 % | 0.0289, 94.31 % |
  | TP4_FITQ2, 3.25 map | 0.0095, 97.77 % | 0.0272, 95.45 % |
  | PP5_FITQ2, 2.60 map, 32 layers | 0.0145, 97.64 % | 0.0409, 93.28 % |
  | PP5_FITQ2, 2.60 map, all 40 layers | 0.0161, 97.25 % | 0.0544, 92.69 % |
- **A folder may hold any pairs of codes in a layer.** v0.0.21-beta refused a layer with more than nine pairs of widths
  (gate and up, down). Now every pair of the sixteen codes is taken; gate and up of one expert still share theirs.
- **Several users share a step on PP5_FITQ2.** From 7 users who write answers on, a step of the pipeline takes up to
  four of them, each with its own proposals (`--pair_users_from=7`, `--pair_max_users=4`, on a serve with room for 7
  sessions or more). Each answer has the same bits as with a step of its own. The 2.60 map, 18 sessions, tok/s of all
  users together, counted for seven seconds in the middle of long answers, while all of them write. The table of [that
  release's
  README](https://github.com/anoane/anemone/blob/v0.0.22-beta/README.md#pp5-and-the-map-splits-on-checkpoint-1214-v0022-beta)
  counts other texts, stories of 256 tokens, from the first piece of any user to the last of the slowest one, and is
  lower for the same number of users:

  | Users | A step for each user | Shared steps |
  |---|---:|---:|
  | 8, a story each | 410 | 527 |
  | 12 | 417 | 667 |
  | 16 | 411 | 689 |
  | 8, a program each | 814 | 903 |
  | 12 | 807 | 977 |
  | 16 | 804 | 982 |

  The slowest of 8, 12 and 16 users with a story goes from 40.5, 21.6 and 14.4 tok/s to 53.1, 39.1 and 28.5. One to six
  users keep a step each. `--pair_users_from=0` gives the former steps. For the same reason `--concurrency=multiple`
  has five steps in flight there in place of eight: users share a step only while more of them wait than steps can
  leave. That depth was not measured on its own; `--pipeline_steps=8` gives the former one.
- **Answers on PP5_FITQ2 go on faster while a prompt is read.** Its serve now has up to five of the users' steps in
  flight beside a prompt (`--decode_lane=5`; 1 in v0.0.21-beta), and from 5 users on three steps of up to four users
  (`--lane_pair_users_from=5`, `--lane_pair_steps=3`). Same bits. The price is the prompt's first token. The 3.25 map,
  16 sessions, users with a story each beside one cold prompt of 60K tokens, two leases:

  | Users | `--decode_lane=2`, a step for each user: tok/s together, first token | The default: tok/s together, first token |
  |---|---:|---:|
  | 3 | 129, 14.4 s | 179, 16.9 s |
  | 5 | 133, 14.9 s | 258, 18.1 s |
  | 8 | 138, 15.9 s | 356, 19.7 s |
  | 12 | 131, 15.2 s | 387, 19.4 s |
  | 15 | 132, 15.2 s | 394, 18.6 s |

  v0.0.21-beta's one step was slower still, and its prompt faster: three users beside a cold prompt of 60K tokens, the
  release executables of both, write 64.4 -> 184.7 tok/s together with the 3.25 map and 62.0 -> 174.6 with the 2.60
  one, and the prompt's first token comes after 13.75 -> 17.53 s and 13.32 -> 18.17 s. `--decode_lane=1
  --lane_pair_users_from=0` at the start gives that form back. `--focus=prefill` and `--focus=ttft` keep two steps in
  flight: 5, 8, 12 and 15 users write 219, 299, 249 and 259 tok/s and the prompt's first token comes after 14.9, 15.7,
  15.4 and 15.5 s.
- **TP4_FITQ2 has step programs of its own for several users.** Three or four users can share a step of 8 rows, where
  the smallest one for them had 12 (`--batch_rows=8,8,8,12,16,24,32,48 --batch_verifiers=1,2,4,4,4,4,8,8`). The 2.60
  map, four sessions: four users with a story each 269.5 and 271.6 -> 315.3 and 316.5 tok/s together, three beside a
  cold prompt of 60K tokens 49.4 and 49.8 -> 63.0 and 63.1, one user 176.4 and 176.9 -> 174.7 and 175.4.
  `--batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8` is the former menu.
- **`--concurrency=single` on PP5_FITQ2** drafts as plain PP5 does, for a server with one user. The 3.25 map: one user
  105.9 -> 122.8 tok/s with stories and 227.8 -> 240.3 with code; 16 users would lose 2.3 and 1.1 %, so it is not the
  default.
- **`--prefill_mixed_chunks=2`, off by default,** for prompts of some thousand tokens behind a much longer one, on PP5
  and PP5_FITQ2: such a prompt takes up to eight chunks a turn while the long one has more than four times its tokens to
  read, and the long one still takes a chunk between their turns. The 3.25 map, three prompts of 8,000 tokens behind one
  of 60,000, median first token, 1 -> 2: 6.22 -> 4.16 s without writers, 11.92 -> 7.61 s beside four, 11.58 -> 7.48 s
  beside eight; no prompt later. It is off because the writers pay for it: eight make 305.1 -> 300.4 tok/s together.
- **`--spread_prompt_layers=1`, off by default,** on PP5_FITQ2: other cuts of the pipeline, for a server that reads long
  prompts and has few answers beside them. The 3.25 map: a cold prompt of 60K tokens 5,770 -> 6,447 tok/s, four users
  254.3 -> 244.3 tok/s together, three beside such a prompt 128.9 -> 79.4.
- **More sessions on the four-card splits, when you ask for them.** Where the sessions of `--session_slots=N` do not
  fit, a start of TP4_EXL3, TP4_FITQ, TP4_FITQ2 or TP4_A4NX now plans again with the token embedding in host memory
  (`--tp_embedding_in_host`, 1,262.5 MiB a card) and then with the index keys of three layers divided among the cards
  (`--tp_index_key_shares`, 288 MiB a card and session of 1M). By the start's own fit at 1M TP4_FITQ2 so holds 5
  sessions with the 2.60 map, at 1,024 rows a chunk, and 2 with the 3.25 map and `--wide_rows=512`; TP4_EXL3 holds 3.
  The answers are the same bits. **The only speed figure so far is the 3.25 map's** ([limits](#limits-of-v0022-beta)),
  so a start without a number of sessions leaves both out. At 1M it holds what it held in v0.0.21-beta; with shorter
  contexts four such starts hold one session more, because the cards keep no areas any more that no program used:
  TP4_FITQ2 26 of 128K with the 2.60 map and 11 of 64K with the 3.25 map, TP4_EXL3 10 of 128K and 15 of 64K.
- **`--fitq2_dense=2` and `3`** take only a part of the folder's other matrices: 2 every shared expert and of the rest
  those in fewer bits than the original, 3 only the latter. **`--fitq2_tables=1`** serves a folder's own n-gram
  tables, for a machine with less host memory: the 2.60 map's take 139.5 GiB in place of 195.3, and the answers are a
  little farther from the original weights' (28 long prompts on PP5_FITQ2: KL 0.0430 in place of 0.0409). Both are 0
  by default.
- **Without a default, a user or a measured gain so far:** `--pair_users_from` on PP5 and PP5_A4NX, `--pair_draft_top1`,
  `--pipeline_arrival=returns`, `--prefill_ladder_halves`, `--tp_engram_split`, `--tp_index_share=3` and `4`, and the
  bits of `--step_shell_kernels` other than 1. Same bits as without them, but for `--pair_draft_top1`, which changes
  proposals only. The [user manual](docs/USAGE.md) says what each does.

### Fixed in v0.0.22-beta

- **A PP5 server could give a wrong token, without an error.** This concerns a plain PP5 serve with two session slots or
  more, whatever the axes, from v0.0.16-beta to v0.0.21-beta. While one user alone is answered, PP5 cuts a round of its
  draft into two steps (`--draft_round_steps=2`). When the first step refuses a proposal, the second is void, but it
  still runs. If another user's prompt arrived at that moment, the answer moved to the cards' second queue
  (`--decode_lane`), and nothing kept its next step there behind the void one. On a card that came late to it, the void
  step could write the refused token's state over the right one's. A later token of that answer could then be wrong; the
  answer ended normally and nothing was logged. The state belongs to that one session, so no other user's answer was
  touched, but the next turns of the same conversation may have read it again. We found the fault by reading the code
  and then measured it on the cards, on this version with only the mend taken out: with 135 short prompts arriving
  during four answers of 2,048 tokens, three of the four answers changed from some token on (the 225th, 416th and
  1,273rd), without an error. With the mend none changed. Those prompts came far more often than on most servers, and we
  know no rate for other traffic. Now a session changes its queue only behind its own void steps. **Way out for the
  earlier releases: `--draft_round_steps=1`.** A server with one session slot or with `--decode_lane=0` does not have
  the fault, and no other split has it by its defaults.
- **Short chats without a session identity keep their slots.** A request that only began like an idle chat, with the
  same template or system prompt, took that chat's slot although others were free, and the chat's next turn read its
  history again (a limit that v0.0.21-beta's notes name). Such a request now takes an empty slot, and else the oldest
  one.
- **`--focus=decode` on TP4_FITQ2 and TP4_FITQ** gave prompts chunks of 2,048 rows beside decoding users where
  `--wide_rows=2048` was given with BATCH, so the users waited longer, the opposite of what the focus asks for. They get
  1,024 there, as without the focus.
- **`--decode_lane_hold` had no effect on the longest work of a prompt on PP5_FITQ2,** the FITQ 2.0 experts' products.
  The waits stand before those too.
- **A BATCH menu given by hand whose widest program holds fewer drafts than sessions are open** (`--batch_rows=8,8,8
  --batch_verifiers=1,2,4` with five users) failed every request. A step now takes as many sessions as that program
  holds, the others take turns, and the start says so. The menus of the splits never had this.
- **BATCH steps that were never tried.** On a server whose steps are shorter than the given costs (`--batch_step_us`),
  the first program that ran became cheap and the others stayed dear, so the plan never took them. A program that has
  not run yet now keeps its cost's proportion to the one that ran. A part of a split's own menu now has the menu's costs
  too.
- **A request whose card failed in a void step** (a step that a refused draft had made worthless) was counted as served,
  with a normal end beside the error. It ends as failed now.
- **`anemone serve --help-scheduling` prints its text again** and ends with 0. The command took the split's default
  options in front of its own check and refused itself, in v0.0.21-beta too.
- **A prompt's finished chunk** could wait behind several finished steps of the decoders' second queue. It now lands
  behind one at most.

### Changed in v0.0.22-beta

- **A start with `--fitq2_dense=1` on any other split than PP5_FITQ2 and TP4_FITQ2 is refused by name, with exit 2.**
  v0.0.21-beta took the option there and served the usual weights without a word. Remove it from such a command: the
  start then serves what it served before. The new `--fitq2_tables` is refused in the same way, and
  `--tp_ring_live_rows=1` on the pipelines.

### Faster in v0.0.22-beta

All of these give the same bits as the forms they replace.

- **FITQ 2.0 decode steps** (`--fitq2_fast=111`, 3 in v0.0.21-beta). On PP5_FITQ2 a step runs kernels made for exactly
  a layer's codes, runs the shared expert beside the routed ones, and lets the PRO read a matrix once for all rows.
  Three comparisons, one after the other, with the 3.25 map (several users: answers of 512 tokens, a story, a program,
  prose and an essay in turn, counted only while all of them write, so higher than in the README's table): four users
  379.0 -> 409.0 tok/s together and one user 25.0 -> 23.7 ms a round; one user 115.5 -> 118.9 tok/s; eight users 580.2
  -> 600.3 and twelve 601.9 -> 630.5. On TP4_FITQ2 a step of several users has kernels of its own: four users with the
  2.60 map 383.5 -> 434.4 tok/s together.
- **FITQ 2.0 folders of other widths.** The kernels that read a matrix once for two rows of a step now exist for every
  code from `fq3p5` on and for the quarter codes, `fq0p75` to `fq1p75`. The first layers of both maps gain from the
  latter; the wide codes are for maps to come.
- **Long prompts on PP5_FITQ2.** Layers 2, 8 and 14 score every second token of the context for each row of a prompt's
  chunk; on the CMP cards they have kernels of their own there (`--index_span_kernels=1`). The other splits take the
  same option, but whole prompts are not measured with it, so it is 0 by default. PP5_FITQ2 with the 3.25 map:
  a cold prompt of 500K tokens 5,221 and 5,228 -> 5,391 and 5,398 tok/s, 8K more behind 500K kept 3,252 and 3,268 ->
  3,366 and 3,385, a cold 60K 5,706 and 5,715 -> 5,762 and 5,768.
- **A prompt's chunk on PP5_FITQ2** takes fewer launches in the attention core (`--core_row_blocks=3`). The 3.25 map: a
  cold 60K 5,753 -> 5,870 tok/s, a cold 8K 4,387 -> 4,463, four of 60K together 5,968 -> 6,099.
- **One user on TP4_FITQ2:** the ring sums carry only the rows a step has (`--tp_ring_live_rows=1`), 14.89 -> 14.53 ms a
  round with the 2.60 map, and small products have kernels of their shape (`--step_shell_kernels=1`).
- **Every start.** The check that a card's empty state is empty takes about a second; with 22 sessions of 1M it took 24
  to 42 s of a start.

### For developers

- `--fitq2_fast` is a sum of bits with one table in the source (`ds41f_fitq2_fast.h`); the option's range, its texts and
  the tests follow it. 0 runs the plain launches, the reference of all others.
- A split that runs another split's axis rows may change words of them, for one `--focus` or `--concurrency` only if
  need be (`model_split_support.axis_words`).
- The split programs' tests look at every area of every card's arena: one that no program names is a finding. The
  four-card splits gave back 234 MiB a card at 1,024 prepared rows and 344 MiB at 2,048 (TP4_FITQ2), and the draft's
  prompt arrays now lie in the attention core's scratch (66 and 130 MiB).
- `/v1/anemone/stats` counts the steps by their users (`steps_of_two_users`, `steps_of_three_users`,
  `steps_of_four_users`) and `proposals_left_out`.
- The [credits](docs/CREDITS.md) name every project and every quantized model that was read, with the revisions.

### Limits of v0.0.22-beta

- **TP4_FITQ2 with the 3.25 map holds one session of 1M,** and serves its users one after the other. Two fit
  with `--session_slots=2 --concurrency=multiple --wide_rows=512 --tp_split_overlap=6 --prefill_order=0
  --prefill_decode_share=22` and share steps: two users 256 tok/s together, one user 158 and 177 with two texts, but a
  cold prompt of 60K tokens, read in chunks of 512 rows, only 3,725 tok/s. With `--session_slots=2 --wide_rows=512`
  alone the two take turns.
- **PP5_FITQ2 and TP4_FITQ2 do not take the pack from `--model_dir`.** With `original.anemone` in that folder a start
  ends at once with `the step "open the copies" failed: input or output error`. v0.0.21-beta has the same fault, and its
  server profiles gave this form. Two forms work: with the pack, `--fitq2_dir=FOLDER` and the paths of `tokenizer.bin`
  and `original.anemone` as the last two arguments; without one, `--model_dir=FOLDER --safetensors_dir=FOLDER
  --fitq2_dir=FOLDER`. The mend is planned for v0.0.23-beta.
- **A FITQ 2.0 folder is checked again at every start where the user has no `~/.config` folder,** which takes some 20 s
  for 219 GB: the receipt of the first check cannot be kept there. `mkdir -p ~/.config` is enough.
- **TP4_FITQ2 has no exact recipe,** refuses `--decode_lane`, and refuses `--exl3_expert_rotation=1` and `2`.
- **Two of PP5_FITQ2's new defaults were chosen on the 3.25 map alone** and taken over for the 2.60 map: the shared
  expert beside the routed ones (`--fitq2_fast=47` or more with `--routed_first=1`) and `--core_row_blocks=3`. Same
  bits. With the 2.60 map they are measured only together with all other changes, in the README's table.
- **Shared steps are PP5_FITQ2's alone.** PP5 and PP5_A4NX take the same options, but they are not measured there and
  stay off.
- **No shared steps above 32 session slots.** PP5_FITQ2 holds more with short contexts, by the start's own fit 36 of
  512K and 68 of 256K with the 2.60 map. Every step then takes one user, also beside a prompt. `--session_slots=32`
  keeps the shared steps.
- **TP4_FITQ2's costs of its BATCH programs of 32 and 48 rows are estimates.** A step takes these from five sessions on,
  which a plain start holds only below 1M of context. `--category=code` runs that split's programs without costs, which
  is not measured.
- **More users beside a prompt make its first token later** on PP5_FITQ2 (the table above). `--focus=ttft` and
  `--focus=prefill` choose the prompt.
- **On long prompts the 2.60 map is farther from the original weights** than the published 3.0-bit FITQ 1.0 maps
  ([v0.0.21-beta's table](#new-in-v0021-beta)).
- **Two FITQ 2.0 products of the RTX PRO 6000 (PP5_FITQ2) fail NVIDIA's memory checkers;** no wrong result was found.
  Where 17 to 64 rows of a prompt's chunk go to one expert, two threads copy the same 16 bytes to the same place in the
  card's shared memory (racecheck; v0.0.21-beta too). Where one to seven rows go to one, the product's unused columns
  are multiplied by factors that were never set, and then thrown away (initcheck). In a review's 56 numerical cases, 14
  of them on that card, every result equals the reference bit for bit, and memcheck found no access outside the memory.
- **The requests of one user start in order, also where slots are free.** One whose session has to be loaded or saved
  first holds that user's later requests back until it is done. Without a key file all requests are one user's.
- **Two places of the built-in help are not exact.** `anemone help axes` lists what PP5_FITQ2 adds to
  `--concurrency=single` and `multiple` without saying that only `serve` takes these options. The short usage of
  `--draft_session_acceptance` leaves out that with `--focus=decode` TP4_PRO takes 6, and PP5_A4NX and PP5_FITQ2 also
  with `--concurrency=multiple`; `anemone help knobs draft_session_acceptance` has it right.
- **Limits of v0.0.21-beta that stay:** a TP4 server stopped for more than about 2 seconds in the middle of a step can
  end with a device error; a card that hangs while PP5 reads a prompt of several chunks can leave the open answers
  without their error; and the limits of earlier releases that v0.0.20-beta's notes keep.

### Release check of v0.0.22-beta

The release executable (SHA-256 `735177145e32b59a155ef352c27c1a2c6e6555dad395255a91426b1f18839c19`, source
`984c5051eb46380176cc81e7497869bda382e274`, which prints `Anemone v0.0.22-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU).

- **CPU:** the whole `make check` at that source: 251 host programs in each of the release, debug, thread and profile
  builds, 19 python test programs, the lints, 1,194 header compilations, cppcheck and clang-tidy, the second model's
  build and the audit of 155 CUDA modules. One run of a host test failed on the busy machine, by a fault of the test's
  timing, and passed alone ([VALIDATION.md](docs/VALIDATION.md)).
- **GPU, bits:** the release executable gives every logit of v0.0.21-beta on the 54 golden prompts, one session at a
  time, on PP5, TP4_EXL3, PP5_FITQ2 and TP4_FITQ2 (the 2.60 map), and on 28 long prompts on PP5_FITQ2. With several
  users, builds of the release's source that write out each logit give the same bits for PP5's cut rounds, for JSON
  answers in PP5_FITQ2's shared steps and for TP4_FITQ2's shipped launches against the plain ones; the other
  comparisons of PP5_FITQ2's shared steps and prompts were made with development executables, some with older kernels.
  What ran where, and what was not compared, is in [VALIDATION.md](docs/VALIDATION.md).
- **Speed:** the release executable against v0.0.21-beta's on 28 December 2026, in turns, two starts each (three on
  TP4_FITQ2 with the 2.60 map), no other work on the cards, other work on the machine on 4 of its 192 CPU threads on
  average and 25 at most; README has the table, v0.0.21-beta's figures in brackets. PP5 and TP4_EXL3 did not change:
  every row within 0.6 %, TP4_EXL3 with four sessions of 524,288 tokens too. Several users gained: 16 on PP5_FITQ2
  with the 2.60 map 517.0 tok/s (352.0), four on TP4_FITQ2 with it 347.3 (281.7). One row is slower, the first token
  of a cold 60K prompt beside three users on PP5_FITQ2: 18.17 s (13.32) with the 2.60 map, 17.53 s (13.75) with the
  3.25 map. Those three get 174.6 tok/s (62.0) and 184.7 (64.4) meanwhile.
- **Stability at 1M, mixed users, the release executable:** PP5_FITQ2 with the 3.25 map, 16 sessions, 16.4 minutes and
  1,618 requests, and 9.7 minutes and 516 requests with more users, all sessions busy two thirds of the time;
  TP4_FITQ2 with the 2.60 map, four sessions, 17.0 minutes and 1,304 requests. No request failed, every compared text
  was the same, and after a stop under load a new start went on with the answers it had cut.

## v0.0.21-beta

Anemone v0.0.21-beta serves FITQ 2.0 folders as they are downloaded, on two new GPU splits: PP5_FITQ2, the pipeline over
four CMP 170HX and the RTX PRO 6000, and TP4_FITQ2, the four CMP cards alone. Both are opt-in and lossy, and both were
proven on one map:
[Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw)
at revision `7909f6e2e8`, beside the original weights of checkpoint 1214. The defaults of a start without a FITQ 2.0
folder give v0.0.20-beta's answers (release check below). Packs and maps are unchanged and need no new
download.

### New in v0.0.21-beta

- **`--placement=pp5_fitq2` and `--placement=tp4_fitq2`.** The routed experts come from the folder, everything else
  from the original pack or folder. Nothing is converted: `--fitq2_dir` names the folder (or it lies as `fitq2/` in
  `--model_dir`), its shards are checked against the manifest's SHA-256 at the first start, and the order the kernels
  want is made while a shard is read. The [user manual](docs/USAGE.md) has the commands.

  | GPU split | Cards | Layers from the folder | Sessions of 1M | Rows a prompt chunk |
  |---|---|---|---:|---:|
  | PP5_FITQ2, the default | 4 × CMP 170HX + RTX PRO 6000 | 0 to 31; the PRO runs 32 to 39 from the original weights | 18 | 1,024 |
  | PP5_FITQ2, `--fitq2_original_from=40` | the same | all 40 | 22 | 1,024 |
  | TP4_FITQ2 | 4 × CMP 170HX | all 40 | 4 | 2,048 |

  Sessions are what the start's own fit holds on the reference machine with nothing else on the cards. TP4_FITQ2 falls
  back to chunks of 1,024 rows where a card has 170 MiB or more less free, and says so.
  TP4_FITQ2 reads a prompt in chunks of 2,048 rows while no other user decodes; beside decoding users a chunk has at
  most 1,024 rows (`--prefill_decode_rows=1024`, part of the BATCH set).
- **All sixteen codes of the format,** `fq0p5` to `fq6` and `plain8`, another one for each matrix if the folder has it
  so. Each has plain launches and fast ones for a decode step and for a prompt chunk, on both kinds of card; the two
  give the same bits. `--fitq2_fast=0` runs the plain ones, for finding a fault.
- **Quality, against the original weights' logits.** Prompts and positions are the same in each row; KL is the mean
  over the positions, in nats a token (NLL below too), top-1 the share of positions with the same first choice.

  | Weights | Golden 54 (7,969 positions): KL, top-1 | 28 long prompts (3,584 positions): KL, top-1 |
  |---|---:|---:|
  | PP5_FITQ2, 32 layers from the map | 0.0145, 97.64 % | 0.0409, 93.28 % |
  | PP5_FITQ2, all 40 layers | 0.0161, 97.25 % | 0.0544, 92.69 % |
  | TP4_FITQ2, all 40 layers | 0.0157, 97.39 % | 0.0544, 92.44 % |
  | FITQ 1.0, the published hybrid map, 3.0 bpw (TP4_FITQ) | 0.0148, 97.53 % | 0.0373, 94.28 % |
  | FITQ 1.0, the published K3 map, 3.0 bpw (TP4_FITQ) | 0.0170, 97.74 % | 0.0423, 93.95 % |

  The 435 golden prompts, 7 to 452 tokens each: 66,272 positions, a context of 32,768 tokens, one request at a time. The
  original's own NLL on them is 0.0836.

  | Weights | KL | Top-1 | NLL |
  |---|---:|---:|---:|
  | PP5_FITQ2, 32 layers from the map | 0.0181 | 97.26 % | 0.1021 |
  | TP4_FITQ2, all 40 layers | 0.0202 | 97.11 % | 0.1049 |
  | FITQ 1.0, the published K3 map, 3.0 bpw (TP4_FITQ, v0.0.14-beta) | 0.0206 | 97.07 % | 0.1037 |
  | EXL3, the published 2.9 bpw map (TP4_EXL3, `--exl3_expert_rotation=3`; captured with v0.0.18-beta) | 0.0271 | 96.31 % | 0.1173 |
- **TP4_FITQ2 spreads the routed experts four ways by layer** (`--exl3_expert_rotation=4`), with the draft on all four
  cards and prompt chunks of 2,048 rows where they fit and nobody else decodes. Its answers are not bit-identical to
  those of rotation 3, the form TP4_EXL3 runs. Measured against the original's logits, rotation 4 minus rotation 3,
  paired 95 % intervals:

  | Prompts | KL | NLL | Top-1, points |
  |---|---:|---:|---:|
  | 80 prompts, chosen before the run | -0.00073 [-0.00217, +0.00061] | -0.00043 [-0.00252, +0.00154] | +0.02 [-0.22, +0.27] |
  | all 138 prompts | -0.00065 [-0.00143, +0.00007] | +0.00048 [-0.00060, +0.00155] | -0.07 [-0.24, +0.09] |

  On the other 58 of the 138 the NLL alone was worse by 0.0013 [+0.0002, +0.0024]; the 80 were run to decide it.
  `--concurrency=multiple --exl3_expert_rotation=3 --tp_draft_layers=0` brings the form with rotation 3 back.
- **TP4_FITQ2 gives answers 22 % of the time while it reads a prompt,** in its set for several users
  (`--prefill_decode_share=22`; 20 in that of TP4_EXL3). Same bits. Three users who write a story each while a prompt of
  60K tokens is read get 46.6 tok/s together; the prompt is read at 3,858 tok/s and the longest pause in an answer is
  391 ms. The release executable with the split's defaults, 1M of context, four sessions, at most 1,024 rows a chunk
  beside the users, two starts, while other work ran on the same machine.
- **TP4_FITQ2 reads the last rows of a prompt in chunks of up to 448 rows** in its set for several users
  (`--prefill_tail_rows=448`; 128 in that of TP4_EXL3). Same bits. A prompt of 8,326 tokens has its first token after
  2.22 s (2.39 with 128), one of 59,189 after 11.49 s (11.67); where the last chunks stay the same nothing changes.
  1M of context, four sessions, 2,048 rows a chunk, two starts each, while other work ran on the same machine.
- **A decode step of TP4_FITQ2 starts its routed experts before the shared expert** that runs beside them, in its set
  for several users (`--routed_first=1`). Same bits. One user is faster, four are a little slower. Each continues
  5,000 to 6,400 tokens of a technical manual by 1,024 tokens: one gets 169.8 tok/s (165.1 with `--routed_first=0`),
  four together 381.1 (384.3, lower in each of eight runs); `--routed_first=0` takes that back. 1M of context, four
  sessions, 2,048 rows a chunk, temperature 0, two starts each, while other work ran on the same machine. The README's
  users write stories, a C program and an explanation, and its four users stories alone, where the fewest drafts are
  accepted (280.7 tok/s together): its figures and these do not compare.
- **TP4_FITQ2 calls its routed experts once for each half of a prompt chunk** (`--tp_split_overlap=5`, its default; 7 on
  TP4_EXL3). One call for the whole chunk, `--tp_split_overlap=6`, was slower here. Same bits. Prompt tokens read a
  second:

  | Prompt | 5, the default | 6 |
  |---|---:|---:|
  | 8K, alone | 3,386 | 3,277 |
  | 60K, alone | 5,124 | 5,070 |
  | 8K, beside three decoding users | 2,593 | 2,496 |
  | 60K, beside three decoding users | 3,877 | 3,695 |

  1M of context, four sessions, 2,048 rows a chunk alone and 1,024 beside the users, two starts each, while other work
  ran on the same machine, on a development executable from before the three changes above (a share of 20, a tail of 128
  rows, the routed experts not first): compare the two columns only.
- **Prompts that arrive together share chunks on PP5_FITQ2 too,** as on PP5 (`--prefill_shared_chunks`, on by
  default). First tokens at 1,048,576 tokens of context, 18 sessions, 1,024 rows a chunk, 32 layers from the map; one
  prompt after the other in brackets:

  | Prompts sent at once | Mean first token | Last first token | Prompt tokens read a second |
  |---|---:|---:|---:|
  | 2 of 2,153 tokens | 1.13 s (1.46) | 1.31 s (1.48) | 3,298 (2,920) |
  | 2 of 8,593 | 3.14 s (4.29) | 3.63 s (4.32) | 4,730 (3,975) |
  | 8 of 2,255 | 3.05 s (5.00) | 3.80 s (5.11) | 4,747 (3,528) |
  | 8 of 8,430 | 10.83 s (15.60) | 11.87 s (16.79) | 5,682 (4,017) |

  The answers are the same bits either way. One run of two starts a form, no benchmark: compare the two figures of a
  cell.
- `--fitq2_dense=1` (default 0) takes attention, shared experts, index keys, embedding and head from the folder too. On
  PP5_FITQ2 19 sessions of 1M fit with it and `--decode_lane=0`; with the default lane 18 fit, as without the option.
  Against the original weights' logits, PP5_FITQ2 with 32 layers from the folder, the default 0 in brackets:

  | Prompts | KL | Top-1 | NLL |
  |---|---:|---:|---:|
  | golden 54 | 0.01450 (0.01446) | 97.62 % (97.64) | 0.0997 (0.1004) |
  | 28 prompts of 2K and 4K tokens | 0.0424 (0.0409) | 93.39 % (93.28) | 0.3464 (0.3463) |

  On the 28 the KL is larger by 0.0014, paired 95 % interval -0.0002 to +0.0030. A decode step of one user took
  25.2 ms in structured text, 25.3 in code and 23.8 in prose (24.0, 24.0 and 22.2 without it), and a prompt of 60K
  tokens was read at 6,105 to 6,124 tok/s (5,710 to 5,752): 1M of context, 1,024 rows a chunk, development runs while
  other work ran on the same machine. Its quality on TP4_FITQ2 is not measured on long prompts.
- `--exl3_expert_rotation=4`, `--engram_ahead`, `--routed_first`, `--fitq2_original_from` and `--fitq2_fast` are new
  options.
- **The decoders' second queue on PP5 (`--decode_lane`, 2 as before) is used only while a prompt is read;** with no
  prompt to pass, their steps run on the cards' own queue. Same bits.
- **Running answers go on while PP5_FITQ2 reads a prompt** (`--decode_lane=1`, the default of its serve). One answer
  beside a cold prompt of 54K tokens: prose 62.8 tok/s (9.9 with `--decode_lane=0`), code 133.4 (25.9). Three answers
  beside it, two of prose and one of code: 92.8 tok/s together (46.2). The price: that prompt alone has its first token
  after 9.205 s (9.197). Same bits. 1M of context, 18 sessions, 1,024 rows a chunk, temperature 0, two starts each,
  while other work ran on the same machine.

### Fixed in v0.0.21-beta

- **PP5_A4NX with the relaxed CMP order did not start.** With `--numerics=relaxed` or `fast`, or
  `--cmp_order=relaxed`, v0.0.20-beta loaded the whole map and then ended with `initialise the state: invalid
  argument`. It asked for scales that such a map does not have. What a plan must hold is now checked before the load.
  The mend is proven for PP5_A4NX by the start's plan on the host and for PP5_FITQ2, which had the same fault, by
  starts on the cards; no A4NX map was started.
- **A request could be refused with a 500 on a full elastic pool.** When an answer ended just as another request was
  given its room, the ended session still held up to a draft's rows that it had no use for.
- **A session that the pool cannot pause, or cannot bring back, says so in a release build.** v0.0.20-beta ended its
  answer without a word in the log. A slow reader of that log no longer holds up the other sessions.
- **A start that is refused says why in a release build:** the program, the card, the layer and the check that failed,
  with the numbers wanted and given, in place of `invalid argument` alone.
- **`cancelled_requests` of `/v1/anemone/stats`** no longer counts answers that a stop string or a finished tool call
  ended. It counts answers cut short alone, as the metrics did already.
- **Prompts in shared chunks beside a decoder that takes turns with them** (PP5 with `--decode_lane=0`): a prompt behind
  a long one was read in chunks of the largest size, not in a pipeline depth's part of it, as it is without the long
  one. Same answers.

### Faster in v0.0.21-beta

- **Long and medium prompts on PP5.** In a prompt's last chunks the decoder's layers now leave out the rows that
  nothing reads, in the attention and in the routed experts, as the text of `--prefill_cone_skip` always said; PP5's
  programs took every row. Same bits. One cold prompt of 2K, 4K, 8K and 60K tokens has its first token after 0.739,
  1.285, 2.071 and 10.50 s (0.754, 1.312, 2.204 and 10.76 with v0.0.20-beta): the gain of the whole release, not of
  this change alone. Both release executables in one window, the same prompts, 1M of context, six sessions, 1,024 rows
  a chunk, two starts each, while other work ran on the same machine.
- **Prompts on the four-card splits.** The n-gram rows of a prompt's next chunk are gathered while the chunk before it
  runs (`--engram_ahead`, on by default for one step at a time and tables in host memory). Without it the four cards
  waited 27 to 42 ms between two chunks of 2,048 rows on TP4_FITQ2. Same bits. On TP4_EXL3
  prompts of 60,465, 61,166 and 61,699 tokens have their first token after 16.36, 16.49 and 16.74 s (16.82, 16.96 and
  17.17 with `--engram_ahead=0`), one of 7,873 after 3.17 s (3.22): the release executable, 1M of context, two sessions,
  1,024 rows a chunk, two starts each, while other work ran on the same machine.
- **A decode step:** attention on the four-card splits, the index scan, the router's tables and the draft's product
  have kernels that read less. Same bits. One user on TP4_EXL3 gets 115.0 tok/s in a story, 285.7 in a C program and
  163.9 in prose (114.0, 282.7 and 162.8 with v0.0.20-beta). PP5 gets 144.6 in prose (143.8) and shows no difference in
  a story and a program, and neither split shows one for four users with a story each. The same window as above.
- **Wide codes of FITQ 2.0.** One layer's routed experts of a 3.25-bit map of 1214 on one CMP 170HX, in microseconds,
  the form before in brackets, two layers: a call of 1,024 rows on whole matrices (PP5_FITQ2) 10,282 (10,892) and
  10,844 (11,055); a call of 512 rows (TP4_FITQ2) of a slice of 640 columns 2,802 (2,950) and 2,966 (3,020), of 512
  columns 2,364 (2,503) and 2,460 (2,772). These are kernel times, not a served map. The 2.60-bit map's default starts
  gain nothing from it.

### For developers

- FITQ 2.0 is a weight format of its own: a reader of the folder, a scalar decoder on the host that every kernel is
  held to, sixteen codes with one table of what each needs, and one function for the order of the words on a card.
  Both splits use the same reader, load jobs and kernels; only the split differs.
- The card test of FITQ 2.0's experts takes a range of cases (`FIRST END`), and `list` names them, so that it runs in
  parts.
- The test programs load the CUDA modules from one shared library a kernel set (`libkernel_images.so`); each carried
  its own copy of 130 MB before. A test that is copied elsewhere needs the library beside it. `anemone` still carries
  its modules itself.

### Limits of v0.0.21-beta

- **One FITQ 2.0 map was served.** Codes and mixes that the 2.60-bit map does not have are proven by kernel tests on
  both kinds of card, not by answers. A map of other widths may hold fewer sessions.
- **TP4_FITQ2 holds four sessions at 1M** with the 2.60-bit map.
- **TP4_FITQ2 has no exact recipe** and refuses `--exl3_expert_rotation=1` and `2`.
- **A layer of a FITQ 2.0 folder may hold at most nine pairs of widths** (gate and up, down). A folder with more is
  refused with the count found and the limit.
- **`anemone help knobs` gives one answer beside a prompt on PP5_FITQ2 as the mean of prose and code** (17.9 to 98.1
  tok/s, `--decode_lane`); the entry above has the two apart.
- **`--decode_lane` is refused on TP4_FITQ2.** With `--decode_lane` given on PP5_A4NX or TP4_FITQ: not run on cards;
  their default is 0.
- **Short chats without a session identity can lose their kept tokens to one another**, as in v0.0.20-beta: a request
  that begins like an idle chat of fewer than about 3,970 tokens takes that chat's slot although others are free, and
  the chat's next turn reads its history again. Answers are not affected; a session identity for each chat (for
  instance `session_id`) avoids it.
- **On long prompts the 2.60-bit map is farther from the original weights** than the published 3.0-bit FITQ 1.0 maps
  (the table above).
- **PP5_FITQ2 holds more sessions than PP5 and decodes more slowly.** At 1M of context, 18 sessions against 6, one user
  gets 96.4 tok/s in a story, 226.1 in a C program and 143.3 in prose (PP5: 115.9, 252.9 and 144.4), and three users with
  a story each beside a prompt of 60K tokens 66.1 together (117.2). The README
  of that release has the whole table; [v0.0.22-beta's
  README](https://github.com/anoane/anemone/blob/v0.0.22-beta/README.md#pp5-and-the-map-splits-on-checkpoint-1214-v0022-beta) gives v0.0.21-beta's speeds in brackets. The
  figures above that name no release executable come from development runs, each with its conditions.
- **Limits of v0.0.20-beta that stay:** a TP4 server stopped for more than about 2 seconds in the middle of a step can
  end with a device error; a card that hangs while PP5 reads a prompt of several chunks can leave the open answers
  without their error; a slow start is still not explained; and the limits of earlier releases that v0.0.20-beta's
  notes keep.

### Release check of v0.0.21-beta

The release executable (SHA-256 `6f8ff656d5e8d3cb288d657e2f0b6fe52b68e243005da7015aa533d2ba385959`, source
`88897f013605f14318bef3bfb3e0b3e9d75f720a`, which prints `Anemone v0.0.21-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU).

- **CPU:** the whole `make check` at that source: 246 host programs in each of the release, debug, thread and profile
  builds, 18 python test programs, the lints, 1,173 header compilations, cppcheck and clang-tidy, the
  second model's build and the audit of 153 CUDA modules. Two python tests, one run of a host test and the audit's list
  of required traps failed there; all four were mended outside the executable and ran again
  ([VALIDATION.md](docs/VALIDATION.md)). The published source gives the same executable.
- **GPU, on the release executable,** the 54 golden prompts, 7,969 positions, every bit of every logit: PP5 and TP4_EXL3
  (at its default, `--exl3_expert_rotation=3`) equal v0.0.20-beta; on PP5_FITQ2, and on TP4_FITQ2 at its default
  rotation, `--exl3_expert_rotation=4`, with chunks of 2,048 rows, the fast launches equal the plain ones.
- **GPU, on development executables with the release's 153 kernel modules, byte for byte** (each run's executable is
  named in [VALIDATION.md](docs/VALIDATION.md)): FITQ 2.0's fast launches equal the plain ones in every logit bit: on
  TP4_FITQ2 at `--exl3_expert_rotation=4` golden 54, 28 prompts of 2,049 to 4,645 tokens and one of 27,901; on PP5_FITQ2
  golden 54 and the same 28; TP4_FITQ2's decode steps of 2, 3, 4, 5, 7 and 8 rows, each against a plain capture of the
  same rows. Golden 54 on TP4_FITQ equals v0.0.20-beta's. The kernels of the routed experts pass 438 cases on a CMP
  170HX and the same 438 on the RTX PRO 6000.
- **Stability runs at 1M, mixed users:** PP5_FITQ2, 18 sessions, 16.9 minutes, 1,882 requests; TP4_FITQ2, four sessions,
  10.6 minutes, 761 requests; no request failed and every compared text was the same. TP4_FITQ2 on an elastic pool
  that runs out, the release executable, 6.3 minutes: nine sessions were paused and came back, with the same texts.

## v0.0.20-beta

Anemone v0.0.20-beta is about stability and correctness, as v0.0.19-beta was. Servers on BATCH serve answers held to a
format and forced tool calls, a server that was stopped for a while goes on where it was, and a card whose driver call
never returns ends the server instead of holding it. Inside, the parts that another model needs too (loading, weight
formats, exchanges between cards) no longer belong to one model. Maps and packs are unchanged and need no new download.

### Fixed in v0.0.20-beta

- **Answers held to a format, and forced tool calls, on BATCH.** v0.0.19-beta answered `response_format`, `tool_choice`
  with `required` or a name, `strict` tools and `parallel_tool_calls: false` with a 400 on every BATCH server, and
  TP4_EXL3's default start at 1M is one. They are served now on every start that takes BATCH by itself. A token that does
  not fit is drawn again before the next step, about 2.5 ms each, and the other sessions of the step wait for it. A
  `--batch_rows` given by hand without `--batch_wide_head=1` still refuses them, and says so.
- **A PP5 server that was stopped in the middle of an answer** (SIGSTOP; a debugger or a frozen container does the same)
  goes on where it was. v0.0.19-beta took that time for a card that does not answer: stopped for 25 seconds, it cut the
  answer off after 44 of 701 pieces, answered the next request with a 500 and ended. The TP splits are not covered: see
  the limits. Reads of the Engram tables from the drives count only the time the process runs, too, on every split.
- **A driver call that never returns ends the server.** Such a call held the process until a second signal, a limit that
  v0.0.19-beta's notes name. A watch now looks at the open call of every card; after 120 seconds it prints the card, the
  call and the work, and ends the process with status 3, so that a service manager starts it again. On a server with a
  step pipeline (`--pipeline_steps` above 1, as PP5 starts by default) open answers end with an error first, after 10 to
  16 seconds in our runs with a launch that never came back; on a BATCH server they break off with the process.
  `--driver_call_limit_seconds` changes the limit, 0 turns the watch off. With four prompts of 281,000 tokens at once no
  call took longer than a quarter of a second on PP5 and 15 ms on TP4_EXL3.
- **The elastic pool gives all of a session's card memory back.** v0.0.19-beta gave it back in the pieces it was taken in
  and kept some that nobody used (44 MiB a card in our test, 0 now).
- **A failed read of the Engram tables** is asked for again by the clock and no longer by a sum of pauses that a busy
  machine stretches: for as long as blocks of its step have been failing for less than 750 ms. The time between two short
  errors does not count.

### Faster in v0.0.20-beta

- **Drawing a token again for an answer held to a format:** 2.6 ms instead of 167 ms at the beginning of an answer, where
  few tokens fit (median of the draws we replayed). 3,320 replayed draws give the same token.

### New in v0.0.20-beta

- `--step_graphs=2` (PP5; the default stays 1) also captures the form that a prompt's chunks take beside decoders. Same
  texts, 8 to 30 MiB a card, no difference in speed shown.
- `/v1/anemone/stats`: `constraint_redraw_ms`, the time spent on drawing tokens again.
- `make card_tests` goes on behind a failure and names what failed.

### For developers

- **Loading, weight formats and exchanges are the engine's, not the model's:** what a card holds at the end of a load, the
  cards' job lists, the order of a trellis on a card, what the kernels of a codebook can do (one row a codebook), a
  layer's groups of experts, the copies of an exchange, the rings' host side. The programs, the sessions and the bits are
  v0.0.19-beta's: every plan has the same programs, and the logits are the same in every bit (release check, below).

### Limits of v0.0.20-beta

- **A TP4 server that is stopped for more than about 2 seconds in the middle of a step can end with a device error.** The
  cards wait for each other by their own clock, which runs on. v0.0.19-beta has the same limit.
- **A card that hangs while PP5 reads a prompt of several chunks** can leave the open answers without their error: they
  then break off when the watch ends the process, after 120 seconds. Seen in tests on the host, not on cards.
- **A slow start is still not explained.** One start of v0.0.19-beta took 203 seconds instead of about 65. Free memory that
  is broken into small pieces makes a start slower; we have no fair comparison yet, and nothing changed here.
- **No speed was measured for this release.** The README's speed tables are v0.0.18-beta's.
- **Limits of v0.0.19-beta that stay:** eight users on TP4_FITQ's K3 map with `--concurrency=multiple` at 1M on the elastic
  pool (17 sessions fit; `--session_slots=8` is faster there); TP4_EXL3 is unqualified on 1214 and needs
  `--exl3_unrated_map=1`; on PP5 a long prompt read beside streams has its first token 4 to 5 % later than in v0.0.18-beta
  (`--core_row_blocks=1` avoids it); and the limits of v0.0.18-beta that v0.0.19-beta's notes keep. Ended are: held answers
  on BATCH, the elastic pool's pieces, the card that holds the server, and the drive whose late errors were asked for again.

### Release check of v0.0.20-beta

The release executable (SHA-256 `99d2c93f611d905ebf0b0153c53cd1b0c10d4443fcb8a1dca5ca62f842acc03e`, source
`c6df07ba2dd181ff215233eb3ffb5bf7bed940c0`, which prints `Anemone v0.0.20-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after that source change
only documentation and two tests.

- **CPU:** the whole `make check`: 230 host programs in each of the release, debug, thread and profile builds, 18 python
  test programs, the lints, 1,095 header compilations, cppcheck and clang-tidy (0 findings), the second model's build and
  the audit of 143 CUDA modules. The server-profile parser check passed 7 of 7 on the release executable.
- **GPU, on the release executable:** logits equal to v0.0.19-beta's in every bit: golden 54 on PP5 and on TP4_EXL3, 7,969
  positions each. Stability: PP5 at 1M, six sessions, 1 to 16 mixed users, 14.6 minutes, 1,294 requests, 1,028 of 1,028 compared
  texts the same, 23 of 23 codes of the growing conversation right up to 536,659 tokens; TP4_EXL3 at 512K on BATCH (elastic
  pool, 21 sessions), 1 to 16 mixed users, 14.7 minutes, 937 requests, 737 of 737 texts the same, 20 of 20 codes up to 166,660
  tokens; TP4_EXL3 at 128K, four sessions on an elastic pool of 40,960 tokens that runs out, 11.2 minutes, 35 of 35 texts the
  same, four sessions paused and all four back. No request failed in any of them. Stopped under load the servers left with
  status 0 after 2.2, 13.3 and 2.3 seconds and told or finished every open request. Resident memory stood still: PP5 198.6 and
  198.7 GiB, TP4_EXL3 198.4 GiB at the start and the end.
- **GPU, on the source before the last two changes of text:** 108 runs of `make card_tests`: 100 passed, 8 had nothing to compare, none failed.
- VALIDATION.md has the hung card's runs and what was checked on development executables.

## v0.0.19-beta

Anemone v0.0.19-beta is about stability: a card that refuses a session memory, a drive that fails for a moment or a
client that misbehaves now costs one request at most and not the server, and a server whose card or drive has really
failed ends with a failure code, so that a service manager starts it again. TP4_EXL3 and TP4_FITQ hold more sessions, up
to 32 open at once on BATCH (8 before), and TP4_EXL3, which runs a public 2.9 bpw EXL3 map of checkpoint 1214, gets most
of the speed work TP4_FITQ had. PP5 decodes faster while it reads a prompt. Maps and packs are unchanged and need no new
download.

### Fixed in v0.0.19-beta

- **A server whose engine has failed now ends.** After a card, driver or step failure v0.0.18-beta stayed up and refused
  every request. Now each open answer ends with an error, `/health` says 503, and the process ends by itself with a
  failure code, within about 30 seconds where the cards still answer. The systemd unit in INSTALL.md has new lines for it
  (its stop time and its limit of starts): take them over.
- **A card that refuses a session's memory** (`--session_pool=elastic`) fails that request alone; its session gives back
  what it held, and its next turn is read again from the start. In v0.0.18-beta the same refusal failed the whole engine:
  every session ended, and the server refused all further requests.
- **A card that has stopped answering** no longer holds the server's end: its close gives up after 10 seconds (for each
  such card, decode lane or image queue), says so, and the process ends with status 1. Where a call of the driver itself
  does not return, SIGALRM ends a server 120 seconds after the engine's failure. The limits below name what is left.
- **A drawn token without a valid number** (faulty card memory, a kernel or a map) ends the engine with a line that names
  session and position. v0.0.18-beta wrote token 0 into the answer and went on.
- **Engram tables on a drive that fails for a moment.** A block that no copy gives is read again after pauses of 50 to
  400 ms, 750 ms in all for a step (about 350 ms on PP5); v0.0.18-beta read every copy twice without a pause and then
  ended every session. A read that ran into its own time limit is not asked for again.
- **A request that fails for its own reasons** (an answer that does not keep to its schema or its tools) keeps its
  session's tokens, so the next request of that conversation is not read again from the start.
- **A stop tells its clients.** Open streams end in an error event, open requests get a 503 with `Retry-After`, new
  connections are refused at once.
- **Connections.** A request's head must be whole 30 seconds after the connection, its body 600 seconds after the head,
  else 408; v0.0.18-beta gave both 600 seconds together, so silent connections could take every place. Without a free file
  descriptor the server waits instead of trying again without a pause.
- **Turns.** With `--prefill_order` but without `--prefill_first`, or with images and `--image_queue=0` (no default start
  has either), a prompt that a step passes over keeps its turn; before, it could wait until the decoders beside it had
  ended. On the elastic pool a free session that another request took no longer holds back the one it was meant for.
- **Messages API.** A tool's name or arguments that the API cannot carry no longer fail the whole answer, and a thinking
  budget that runs out in the middle of a character closes cleanly.
- **Saved sessions.** A save that fails prints a line and counts in `snapshot_saves_failed`.
- **Refused by name:** `--tp_replicated_embedding=0` beside the draft's layers on every card, which `--focus=decode` and
  `--concurrency=multiple` set.

### Changed defaults

- **TP4_EXL3 rotates its experts by layer** (`--exl3_expert_rotation=3`), except with `--exactness=exact`. That levels the
  cards' memory, so more sessions fit. The cards add their parts in another order, so an answer can differ from
  v0.0.18-beta's; against the original weights the quality is the same or a little better (KL on three sets 0.0228 /
  0.0514 / 0.0501, before 0.0233 / 0.0520 / 0.0497). Sessions saved by v0.0.18-beta are not loaded: their prompts are
  read again, once. `--exl3_expert_rotation=0` gives the old order and its fewer sessions.
- **TP4_EXL3's default start at 1M serves 2 sessions on BATCH**, where v0.0.18-beta served 1 on thin steps. BATCH steps
  the sessions together and reads prompts in chunks of 1,024 rows, not 2,048, so a long cold prompt takes longer.
  **It does not serve answers held to a format:** `response_format`, `tool_choice` with `required` or a name, `strict`
  tools and `parallel_tool_calls: false` get a 400. `--concurrency=single` keeps thin steps, holds 2 sessions too and
  serves them all. TP4_EXL3 moves from thin steps to BATCH also at 128K and 64K, on its elastic pool at 1M, and with a
  given `--session_slots` that BATCH holds now and did not before (4 or 5 at 256K, 7 or 8 at 128K, 9 to 32 anywhere);
  so do some of TP4_FITQ's starts (USAGE.md, `--session_directory`, lists them).
- **BATCH keeps up to 32 sessions open** on TP4_EXL3 and TP4_FITQ (8 before), 8 of them in a step and the rest in turns.
- **PP5 decodes faster beside a prompt** (`--core_row_blocks=2`): 62.3 tok/s instead of 58.8 while a prompt of 53,866
  tokens is read, and that prompt's first token comes after 11.19 s instead of 10.72 s. Alone the prompt is as fast as
  before. `--core_row_blocks=1` is v0.0.18-beta's. PP5_A4NX has the same default; it was not measured there.
- **TP4_EXL3 on thin steps** runs `--rows=8,6`, as TP4_FITQ does: one user at 1M, structured / code / prose, 328.3 /
  225.9 / 155.4 tok/s instead of 318.4 / 219.1 / 151.1, with the same bits.
- **TP4_EXL3's prompts:** exchanges go ahead of the launches beside them (`--tp_exchange_priority=1`) and each card has a
  launcher (`--tp_parallel_launch=2`). With one session of 1M a cold prompt of 53,865 tokens takes 12.80 s instead of
  13.29 s with the first; the launchers, measured on their own, take 13.30 s instead of 13.37 s. A decoder beside a
  prompt writes 0.4 % less.
- **TP4_EXL3 with Engram tables on disk** reads them a step at a time (`--engram_step_io=1`): a prompt of 7,413 tokens
  has its first token after 2.67 s instead of 82.6 s.
- **A second `--rows` program that you did not ask for** never costs a session: where the cards hold more without it, the
  start leaves it out and says so (`step rows:`).
- **On the elastic pool a TP4_EXL3 or TP4_FITQ start that holds few sessions** (one to three on thin steps, fewer than 8
  on BATCH) takes narrower prompt chunks where more sessions fit so, and names both counts; a cold prompt is then read
  more slowly. `--session_slots=N` with the smaller count keeps the wider chunks.

### More sessions in v0.0.19-beta

Counts by the start's own fit at the reference machine's free memory, v0.0.18-beta's in brackets.

- **TP4_EXL3, 2.9 bpw map of checkpoint 1214:** static pool, by default 2 sessions of 1M (1), 4 of 512K (2), 8 of 256K
  (5), 9 of 128K (9) and 14 of 64K (14); elastic pool, by default 8 of 1M (3), 15 of 512K (8) and 18 of 256K (8).
  Sixteen users on the elastic pool's 15 sessions of 512K get 355 to 363 tok/s in all instead of 322, and their first
  token after 1.7 s instead of 8.8 s (median; two runs of a development executable, 23 December 2026), because hardly
  anybody waits for a free session. SERVING.md has the whole table.
- **TP4_FITQ, default start:** at 1M 2 on the static pool as before, and 12 on the K3 map (8) and 10 on the hybrid map
  (8) on the elastic one; with `--concurrency=multiple` 17 and 16 there. Below 1M, all on BATCH:

  | Context | Static, K3 | Static, hybrid | Elastic, K3 | Elastic, hybrid |
  | --- | ---: | ---: | ---: | ---: |
  | 512K | 4 (4) | 4 (4) | 19 (17) | 17 (15) |
  | 256K | 7 (7) | 7 (7) | 13 (8) | 11 (8) |
  | 128K | 9 (8) | 9 (8) | 13 (8) | 11 (8) |
  | 64K | 11 (8) | 10 (8) | 15 (8) | 13 (8) |
  | 32K | 15 (12) | 13 (8) | 15 (8) | 13 (8) |

- **Where prompt chunks of 2,048 rows do not fit but 1,024 do,** TP4_EXL3 now runs again with `--wide_rows=1024`, or on
  BATCH where that holds the sessions, instead of being refused.

### Saved sessions of v0.0.18-beta

- **PP5 and most TP4_FITQ starts** go on from their folder.
- **TP4_FITQ starts that now run BATCH in place of thin steps** save in another folder and read a saved prompt again
  once: by default 16K to 31K on both maps and 32K and 33K on the K3 map (static pool), 512K and 768K on both maps
  (elastic pool). USAGE.md (`--session_directory`) lists all of them; `--concurrency=single` with the rows and rotation
  that v0.0.18-beta printed keeps the old folder.
- **TP4_EXL3** reads every saved prompt again once (above), except with `--exactness=exact`.
- A folder that no start uses any more is not removed. Delete it by hand.

### Faster in v0.0.19-beta

- **TP4_EXL3, TP4_FITQ and TP4_A4NX, the same bits:** index scans keep their scores in memory the attention already has,
  32 MiB a card less, and with prompt chunks of 1,024 rows or more take 64 rows a launch at every context: a cold 50K
  prompt on TP4_EXL3 with one session of 1M in chunks of 2,048 rows 12.59 s instead of 12.88 s. Layer 20 of a prompt chunk
  runs in the same pipeline as the others: prompts of about 2,300 tokens 1.177 s instead of 1.206 s.
- **A short prompt (up to 64 tokens) sent again on TP4_EXL3** goes on from its kept tokens, as on TP4_FITQ (with
  `--exl3_expert_rotation=3`, the default). The kept tokens have the cold read's bits; on thin steps some of the answer's
  logits differ by about 2 millionths (81 of 2,060), on BATCH none. All 109 texts at T=0 were the cold read's. With
  `--tp_decode_round_once=1` (off by default) both splits read such a prompt whole again, new on TP4_FITQ.

### New in v0.0.19-beta

- `--exl3_prefill_form=1` (TP4_EXL3, off by default): a prompt's experts run in INT8. A cold prompt of 54K tokens has its
  first token after 12.09 s instead of 13.20 s, one of 8K after 2.70 s instead of 2.87 s. The bits are not the same: on
  two sets of long texts KL to the original weights did not change measurably, and top-1 agreement fell by 0.24 points on
  one (95 % interval -0.49 to 0) and rose by 0.12 on the other (-0.22 to +0.45). Prompts of fewer than 512 tokens do not
  use it, and a session saved without it is not continued with it.
- `tools/models/deepseek_v41_flash/convert/exl3_ldlq.py` encodes the routed experts of an EXL3 map from the original pack
  and calibration rows that you capture yourself (`DIAG_MOE_ROWS` on a TP4 split, about 14 GB a layer); MODEL_DATA.md has
  the steps.
- `session_isolation_check.py --same_texts` also fails where a request does not get the text it got alone: a check for PP5
  at its defaults. On a TP split texts may differ without a fault.
- `/v1/anemone/stats`: `snapshot_saves_failed`, `request_prepare_ms` and `request_prepare_longest_ms`.

### Measured on checkpoint 1214

**This release was not benchmarked.** The README's speed tables are v0.0.18-beta's, measured on its release executable on
23 December 2026. Every figure above is a comparison of one change, on a development executable of 23 December 2026,
unless it says otherwise. What to expect against the README's tables:

- **PP5:** the same bits and the same programs, but for a prompt's chunks beside decoders (`--core_row_blocks=2`, above).
- **TP4_FITQ, one user with `--concurrency=single`:** the same bits; a cold prompt should be a little faster (index scans,
  layer 20). The default 64K start holds more sessions than the tables' 8; `--session_slots=8` gives their start.
- **TP4_EXL3** has no row in the tables. One user of the new default start at 1M (BATCH, prompt chunks of 1,024 rows) was
  not measured against `--concurrency=single` (chunks of 2,048 rows); a long cold prompt takes longer on the default.

### Limits of v0.0.19-beta

- **BATCH does not serve answers held to a format or forced tool calls** (above); `--concurrency=single` does.
- **Eight users on TP4_FITQ's K3 map with `--concurrency=multiple` at 1M on the elastic pool:** 17 sessions fit, and eight
  streams get 392 to 396 tok/s in all; `--session_slots=8` gives 422 to 427, as v0.0.18-beta did.
- **TP4_EXL3 stays unqualified on 1214** and needs `--exl3_unrated_map=1`. Its session table was planned by the start's
  fit, not served count by count on the cards.
- **On the elastic pool** a session's card memory is given back in the pieces it was taken in, so the cards can hold a
  little more than the pool counts (about 50 MiB a session at the defaults, by reading; far more for a session that
  `--session_pool_growth`, off by default, had paused). A card without room then refuses one request; no other is touched.
- **A drive whose errors come late** holds a step for as long as its reads take, up to five times.
- **PP5: a long prompt read beside streams** has its first token 4 to 5 % later than in v0.0.18-beta: with 53,866 tokens
  11.19 s instead of 10.72 s beside one stream, 13.29 s instead of 12.67 s beside three; a longer prompt loses more.
  `--core_row_blocks=1` avoids it.
- **A card that stops answering can still hold the server** where a step is launched kernel by kernel: with
  `--step_graphs=0`, on a card whose step graphs are full, in a step with images, and on PP5, new by default, in a
  prompt's chunks beside decoders (`--core_row_blocks=1` launches those from graphs as before). The launch may then block
  in the driver, and only a second signal ends the process.
- **The other limits of v0.0.18-beta stay,** but for two on TP4_FITQ: with `--exl3_expert_rotation=0` on the elastic pool a
  start serves at least the session count its fit ladder prints, and most of the starts listed there as stepping one
  session at a time run BATCH again (not 768K on the static pool and `--focus=decode` at 512K on the elastic pool, both on
  the hybrid map).

### Release check of v0.0.19-beta

The release executable (SHA-256 `82256c324f05974a782450afbb58a490d1b5414cefd03ef1bc2f1846e7b7dff5`, source
`d8aaf4cec726f32af7044b6a1630cae801e383e7`, which prints `Anemone v0.0.19-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after that source change
only documentation.

- **CPU:** the whole `make check` passed at the release source: 218 host programs in each of the release,
  debug, thread and profile builds, 18 python test programs, the lints, 1,056 header compilations, cppcheck and
  clang-tidy (0 findings), the second model's build and the audit of 143 CUDA modules. The server-profile parser check
  passed 7 of 7 on the release executable. No start compared holds fewer sessions than it was asked for or than
  v0.0.18-beta gave.
- **GPU, on the release executable:** PP5's logits on golden 54, and TP4_EXL3's on golden 54 and long54, equal to
  v0.0.18-beta's in every bit (TP4_EXL3 with `--exl3_expert_rotation=3` on both); mixed users for 15.0 minutes on PP5 at 1M
  (1,010 requests) and 14.5 minutes on TP4_EXL3 at 512K (775 requests) without a failure, every compared text the same;
  TP4_EXL3 once more for 52.9 minutes (6,670 requests, no request failed, 4,945 texts the same; VALIDATION.md has the
  server's memory);
  eight long sessions together on both, every text the one its prompt gives alone; clients that leave, 154 of 154 texts of
  the others equal; TP4_EXL3 at its defaults, 160 of 160 answers equal alone and together.
- **GPU, on development executables whose changes are all in the release:** the long stability runs, the card that refuses
  memory, the INT8 prompt products against their host reference, the checked kernels. VALIDATION.md names each.
- **Not measured:** speed (above). One start of PP5 on a machine under heavy load took 203 seconds to be ready instead of
  about 60; two later ones under the same load took 60 and 61 seconds, and the cause of the slow one was not found.

## v0.0.18-beta

Anemone v0.0.18-beta reads prompts faster, lets a short prompt or a picture pass a long one on PP5, answers a single
user faster on TP4_FITQ with `--concurrency=single`, and holds more sessions: at contexts of 512K and less on PP5's
default start, and at 1M on PP5 with `--concurrency=multiple` and on TP4_FITQ's elastic pool with
`--concurrency=single`. It also fixes faults of v0.0.17-beta that could stop a TP server, keep a session busy long after
its answer had ended, or make a saved conversation be read again from its start. Checkpoint 1214 is served on PP5 and
TP4_FITQ as before; maps and packs are unchanged and need no new download.
### Fixed in v0.0.18-beta
- **A saved session could be removed while a request waited for it.** Saving the old session of a slot could remove the
  very file that a waiting request was about to load; its prompt was then read again from the start. No answer was
  wrong. It needs 64 saved sessions, or a folder at `--session_directory_mib`. v0.0.17-beta has this fault.
- **TP splits with `--tp_images=1 --session_pool=elastic` could stop answering.** While a request's images were encoded
  on a slot that had held a long session (from about 80,000 tokens), another request could find the pool out of memory,
  and the server then answered no more requests. v0.0.17-beta has this fault.
- **TP splits with `--session_pool=elastic`, a card that stops answering.** A session that gave its room back could wait
  for that card without a limit, and every request with it. That wait now ends after 10 seconds and the requests fail.
  v0.0.17-beta has this fault.
- **Session folders.** On NFS, SMB, 9P and Ceph a large session's save is sent as it is written, so it is no longer
  given up at `--session_file_limit_seconds` only because the folder sends everything at the close (a FUSE folder still
  can: see the limits). The folder is brought back to its bound before a save's file is written too, not only after it.
  A folder that stops answering no longer holds every stream for up to 0.2 s, and one hung save at the server's end no
  longer loses the others: the end gives up after about 33 s without progress (at the default
  `--session_file_limit_seconds=10`) and says how many sessions were not saved; a slow folder that still moves takes as
  long as its files need.
- **`--prefill_first=1` on PP5.** With `--prefill_mixed_chunks=1` (the default but with `--focus=prefill`) a prompt with
  16 tokens or fewer left to read no longer waits until every chunk of a long prompt is read; with 0 it still can.
- **`--head_screen=1`, off by default and PP5's alone in v0.0.17-beta.** With made-up weights it could give a wrong
  token. No case with real weights is known: 0 of 14,400 rows differed. Its bound is now derived for each class of card,
  and a card of another class is refused by name.
- **Images.** Closing the connection of a request with many images frees the image worker. Large images no longer stop
  every stream while they are identified. One request may hold at most 1,073,741,824 pixels in all (status 400,
  `image_pixels_limit`).
- **Smaller faults.** TP4_FITQ with `--wide_rows=0` and `--rows=2` to `7` no longer writes past the shared index scans'
  buffer. With `--pipeline_retire=mark` a card's worker no longer sleeps on a step that is ready. A request that fails
  alone no longer tells its client that the server answers no more requests.
- **A cancelled answer could keep its session beside a long prompt.** On TP4_FITQ's default start, and wherever
  `--prefill_first=1` runs without a decode lane (`--decode_lane=0`), an answer whose client had gone or that had met a
  stop string kept its session until the other sessions' prompts were read. A prompt that was cancelled waited in the
  same way. Both now end once their step in flight is done. v0.0.17-beta has this fault.
### Faster in v0.0.18-beta
Figures of v0.0.17-beta's release executable in brackets; "instead of" compares the same build without the one change.
- **Cold prompts on PP5**: a cold 50,000-token prompt is read at 5,638 tok/s (5,310), one of 1,046,528 tokens has its
  first token after 221.7 (232.4) s.
- **Cold prompts on TP4_FITQ**: a cold 50,000-token prompt is read at 4,943 tok/s (4,674) with the K3 map and at 4,926
  tok/s (4,667) with the hybrid map, one session of 1M (`--concurrency=single`).
- **What makes cold prompts faster, with the same bits.** PP5's CMP cards: the attention computes a row's scores in one
  block (`--core_row_blocks=1`), ordered expert tiles from 256 rows (`--expert_tile_rows=256`, 512 before and on the TP
  splits), and the products of the routers and of the index compressor take 64 outputs a block (`--dense_staged=64`, 16
  before). A prompt of 2,093 tokens alone has its first token after 0.67 s (0.75 s). TP4_FITQ: the kernels of a chunk's
  exchanges go ahead of the launches beside them (`--tp_exchange_priority=1`).
- **Short prompts and pictures beside a long prompt on PP5** (`--prefill_mixed_chunks=1`, the default of `serve` but
  with `--focus=prefill`; `--image_queue=1`): a short prompt's chunk is filled with the long prompt's next rows, and
  images have a queue of their own on the encoder's card. Three seconds behind a prompt of 53,864 tokens, a prompt of
  869 tokens has its first token after 1.33 s instead of 2.50 s (1.46 s instead of 2.80 s with a stream decoding beside
  both), and a picture of 1,006 tokens after 2.1 s instead of 14.0 s; the long prompt's own comes after 10.30 s instead
  of 10.26 s. In six conversations a request takes 2.63 s on average, first token to last, instead of 2.77 s
  (v0.0.17-beta 2.81 s), and each stream decodes at 61.4 tok/s (60.8). The answers are the same.
- **One user on TP4_FITQ** (`--rows=8,6`): a round of five drafts runs a program of six rows, not of eight, with the
  same bits. One stream at 1M with `--session_slots=1`, structured / code / prose: 422.6 / 360.0 / 220.2 tok/s on the K3
  map instead of 406.5 / 346.8 / 212.2, and 405.2 / 345.4 / 196.6 on the hybrid map instead of 389.1 / 331.9 / 189.1. It
  applies to starts that step one session at a time (`--concurrency=single`, `--session_slots=1`); the default start at
  1M, two sessions, gains nothing from it.
- **Answers on PP5** (`--head_screen=1`): the target's token comes from a small copy of the output head and the exact
  rows of the few tokens that can win; the tokens are the same. One stream at 1M: 150.6 tok/s at T=0 instead of 147.6
  and 144.7 at T=1 instead of 142.0; six at once 389.8 instead of 381.8 and 378.2 instead of 369.4. A step that holds a
  request with top_p below 1 or with top_k takes the whole head as before and gains nothing; answers held to
  `json_object` alone gain nothing either. The copy takes 84 MiB on the RTX PRO 6000; a start whose sessions fit only
  without it runs without it and says so. At a temperature the drafts are drawn a little sharper
  (`--draft_race_percent=120`), which accepts 1 % more of them.
- **`top_p` below 1 on the TP splits**: the cards agree on the nucleus in one exchange (`--sampler_top_k_single=2`), and
  the draft no longer searches one (`--tp_draft_top_p=0`). One stream on the K3 map, T=1, top_p 0.95: 268.8 / 262.6 /
  127.8 tok/s (214.6 / 209.2 / 99.5); the tokens are the same.
- **Streams beside a cold prompt on PP5 with `--focus=decode`** (`--decode_lane_hold=100` there, 0 elsewhere): a
  prompt's chunk lets a decode step on its card go first. While a prompt of 53,863 tokens is read, one stream gets 80.3
  tok/s instead of 56.9 and three get 76.4 each instead of 54.3; over their whole answers 87.5 instead of 78.1 and 82.8
  each instead of 67.9. The limits below give its price.
### More sessions in v0.0.18-beta
- **PP5 at `--session_slots=max`** puts the image encoder on the card with which the most sessions fit
  (`--image_encoder_by_fit=1`), and the room a session keeps for the rows of its images shrinks where that lets more
  sessions fit (`--image_session_rows`; a prompt with more images than fit there then waits for new ones more often): 12
  sessions of 512K (11), 23 of 256K (17), 40 of 128K (25) and 54 of 64K (32); 1M stays at 6.
- **PP5 with `--concurrency=multiple`** keeps the experts' scale codes in 4 bits (`--expert_scale_bits=4`, same bits in
  the answers): 8 sessions of 1M (6), 16 of 512K, 30 of 256K, 50 of 128K and 68 of 64K at `--session_slots=max`.
- **TP4_FITQ** keeps no scratch any more for experts that no layer runs, so more sessions fit; counts by the start's
  fit, v0.0.17-beta's in brackets. Default start: 1M keeps 2 sessions, 8 with `--session_pool=elastic`; elastic 512K
  holds 17 (13) on the K3 map and 15 (12) on the hybrid map; static 512K on the hybrid map 4 (3); static 32K on the K3
  map 12 (8). With `--concurrency=single`: elastic 1M 17 (15) and 16 (14), static 256K on the K3 map 3 (2), static 512K
  on the hybrid map 3 (2). With `--concurrency=multiple`: static 512K 4 (2) on both maps. Of 3,744 starts with
  `--session_slots=max` compared, three come up with fewer sessions than before, or with as many and narrower prompt
  chunks (see `--exl3_expert_rotation=0` in the limits).
### Saved sessions of v0.0.17-beta
- **PP5** goes on from v0.0.17-beta's folder; sessions with text alone load.
- **Sessions that hold images** are read once more on every split: images are now identified by another digest.
- **TP4_FITQ**: most starts go on from v0.0.17-beta's folder. Some save in another one and read a saved prompt again
  once: by default 32K on the K3 map, 768K on the hybrid map's static pool and 1M on its elastic one, and contexts of
  24K to 33K; also starts with `--focus=decode`, with `--concurrency=multiple` on the static pool at 512K on both maps
  and at 256K on the hybrid map, and several with a given `--session_slots`. USAGE.md (`--session_directory`) lists them
  with the options that keep the old folder.
- **TP4_FITQ with `--fitq_decode_k_order` below 3, `--fitq_shared_operand_rows=0` or `--exl3_tc_form` other than 1**
  takes another folder than v0.0.17-beta, which kept such sessions beside the default's although they were computed with
  other arithmetic. An explicit `--fitq_prefill_form=1` beside such an option is now refused by name.
- A folder that no start uses any more is not removed. Delete it by hand.
### New in v0.0.18-beta
- `--rows=R,R` (generate and serve): a second, narrower program beside the widest one.
- `--tp_index_share=2` (off by default): BATCH steps share their index scans too, the same bits by host tests; not
  measured on a card.
- `DIAG_SAMPLER_NUCLEUS=1` counts which exchange found each nucleus.
### Measured on checkpoint 1214
On the reference machine on 23 December 2026, on the release executable, original weights on PP5 and the published maps
on TP4_FITQ, through the same client and prompts as v0.0.17-beta's measurements, T=0, thinking off; v0.0.17-beta's
release executable in brackets. The README has every column and the exact settings.

| Original PP5 on 1214 | v0.0.18-beta (v0.0.17-beta) |
| --- | ---: |
| One stream at 1M, structured / code / prose (tok/s) | 252.3 / 175.9 / 144.8 (248.3 / 173.3 / 140.9) |
| Six streams at 1M, all: structured / code / prose (tok/s) | 945.0 / 563.7 / 486.3 (890.8 / 549.1 / 457.5) |
| Fraser at 1M, one stream; six streams, all (tok/s) | 201.0 (195.5); 548.0 (540.9) |
| Cold 50K prompt: first token (s) | 8.87 (9.42) |
| Most 64K sessions (54, v0.0.17-beta 32), all: structured / code / prose (tok/s) | 955.2 / 605.1 / 480.9 (897.4 / 585.8 / 452.5) |
| 1M prompt (1,046,528 tokens): first token (s); then decode (tok/s) | 221.7 (232.4); 108.9 (105.5) |
| Four 1M prompts at once: prefill together; then one stream's decode, mean of the four (tok/s) | 4,728; 75.7 (4,505; 75.2 in v0.0.17-beta's release check, 22 December) |
| Fraser at 512K, 10 nonces: decode, median (tok/s) | 204.2 (202.1) |
| One decoder beside a cold 54K prompt; the prompt (tok/s) | 61.8; 5,003 (65.0; 4,695) |

| TP4_FITQ on 1214 | Hybrid map | K3 map |
| --- | ---: | ---: |
| One user at 1M (`--concurrency=single`: `--rows=8,6`), structured / code / prose (tok/s) | 398.9 / 345.3 / 196.5 (384.5 / 332.8 / 189.4) | 415.7 / 359.3 / 219.6 (405.6 / 345.4 / 211.5) |
| One user at 1M (`--concurrency=single`: `--rows=8,6`), Fraser (tok/s) | 293.1 (278.8) | 302.2 (283.3) |
| Cold 50K prompt (`--concurrency=single`): first token (s) | 10.16 (10.72) | 10.12 (10.70) |
| Default start, BATCH from eight rows: most 1M sessions (hybrid 2; K3 2), all: structured / code / prose (tok/s) | 508.8 / 395.0 / 280.9 (515.6 / 400.6 / 282.4) | 530.7 / 415.2 / 290.2 (532.3 / 414.1 / 290.9) |
| Default start: most 64K sessions (hybrid 8; K3 8), all: structured / code / prose (tok/s) | 1,047.2 / 836.4 / 568.2 (1,055.5 / 842.3 / 572.9) | 1,086.4 / 869.4 / 676.6 (1,086.0 / 869.3 / 679.1) |
| The same 64K sessions, all: Fraser (tok/s) | 466.8 (470.2) | 485.2 (484.8) |
### Limits of v0.0.18-beta
- **`--focus=decode` on PP5 reads a cold prompt more slowly beside streams.** With `--decode_lane_hold=100` a prompt of
  53,863 tokens beside one stream has its first token after 11.45 s instead of 10.57 s, and beside three after 13.75 s
  instead of 12.30 s; prompt and answers together are done sooner (14.90 s instead of 16.68 s, 15.77 s instead of 16.86
  s; one run each). `--decode_lane_hold=0` turns it off.
- **A long prompt read beside short ones on PP5 can end 1 to 4 % later** with `--prefill_mixed_chunks=1` (11.35 s
  instead of 10.89 s beside a conversation). `--prefill_mixed_chunks=0` or `--focus=prefill` avoids it.
- **Streams beside other prompts on PP5.** With a prompt of 32,398 tokens among six conversations each stream decoded at
  58.8 tok/s where v0.0.17-beta gave 64.5, with `--prefill_mixed_chunks=0` too (60.2; two runs each, and part of the gap
  is how the answers happened to overlap); the requests themselves take 3.34 s on average (v0.0.17-beta 3.61 s; 3.52 s
  with `--prefill_mixed_chunks=0`). `--focus=decode` keeps the streams faster.
- **PP5 with `--concurrency=multiple`**: 4-bit scale codes cost one stream a little, 105.1 tok/s instead of 105.8 behind
  a prompt of 99,175 tokens, and a cold prompt of that length 16.07 s instead of 15.96 s. `--expert_scale_bits=8` gives
  six sessions of 1M and the old speed.
- **TP4_FITQ starts that now step one session at a time, where v0.0.17-beta's stepped together.** By default on the
  static pool: 32K and 33K on the K3 map, 30K and 31K on both maps, 24K and 28K on the hybrid map (10 to 12 sessions, 8
  before), and 768K on the hybrid map (2 sessions, as before). With `--focus=decode` on the elastic pool: 512K on both
  maps (9 sessions on the K3 map, 13 on the hybrid map, 8 before) and 768K on the K3 map (12, 8 before). Several users
  at once then decode more slowly. `--concurrency=multiple`, on the static pool with `--wide_rows=2048`, gives the old
  start back.
- **TP4_FITQ starts that read a cold prompt more slowly than v0.0.17-beta's:** `--focus=decode` at 1M on the hybrid
  map's elastic pool (10 sessions with prompt chunks of 512 rows, 6 with 1,024 before; `--concurrency=single` holds 7
  with 1,024), `--focus=decode` at 768K on the static pool of both maps (2 sessions with chunks of 1,024 rows, 1 with
  2,048 before; `--concurrency=single` keeps that one), and eight starts with a given session count whose chunks are now
  1,024 rows, not 2,048 (`--wide_rows=2048` keeps them; USAGE.md names them).
- **TP4_FITQ with `--exl3_expert_rotation=0`.** On the elastic pool a start may print the larger session count of its
  fit ladder and then serve BATCH's 8, at some contexts fewer than v0.0.17-beta: 8 of 512K on the hybrid map, 16 before.
  `--concurrency=single` holds more there (17). On cards with other free memory than the reference machine's,
  `--focus=decode` alone can meet this at 1M. On the static pool, 768K with `--focus=decode` on the hybrid map reads
  prompts in chunks of 512 rows, 1,024 before (`--wide_rows=1024 --tp_draft_layers=0` keeps them).
- **A card that has stopped answering can still hold the server's end**, on every split and in v0.0.17-beta too:
  requests fail within the step's limit, but closing that card waits without one. A second signal ends the process.
- **Exact details in very long prompts.** Asked for single figures and records hidden in 109K to 887K tokens, neither
  the original weights nor a TP4_FITQ map finds all of them, and their order changes with the text. See
  `docs/models/deepseek_v41_flash/SERVING.md`.
- Large images are still misread at times; no fault of the engine's image path was found (`docs/USAGE.md`).
- A session folder on FUSE (sshfs, a mounted object store) may still send a whole file at the close: set
  `--session_file_limit_seconds` above the largest session file's size divided by the link's speed (2.65 GB at 1 Gbit/s
  take about 21 s; 60 is safe).
- With `--shared_prefix_tokens` and two sessions, the second computes a shared beginning that nobody loads (up to 0.68 s
  on its first token), as in v0.0.17-beta.
- TP4_FITQ and TP4_A4NX at T=0: a prompt that goes on from 64 or more kept tokens may give another text than the same
  prompt read cold, as in v0.0.17-beta; `--prefix_reuse=0` reads every prompt cold (not with `--session_directory`).
- TP4_PRO, TP4_EXL3 and TP4_A4NX read a short prompt sent again whole where fewer than 64 of its tokens are kept
  (`--prefix_reuse_tokens`; not measured on checkpoint 1214).
- TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX stay unqualified on 1214.
- `--safetensors_dir` is read without digests of its own; startup prints the digests of the pack the folder converts to.
### Release check of v0.0.18-beta
The release executable (SHA-256 `bcece9879e8b3b8cf966237df91e7d47b287c9019179b24a2a0c01c385910e5c`, source
`3654aee2ce9abbfb9fe93a2c725dbe441163d0df`, which prints `Anemone v0.0.18-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after that source change
only documentation.
- **CPU** (`env -i`, `HOME` an empty folder, no visible GPU): the whole `make check` passed at the release source: 215
  host programs in each of the release, debug, thread and profile builds, 18 python test programs, the lints, 1,035
  header compilations, cppcheck and clang-tidy (0 findings), the second model's build and the audit of 143 CUDA modules.
  The server-profile parser check passed 7 of 7 on the release executable.
- **GPU, on the release executable:** PP5's logits on golden 54 and, at the defaults and with `--focus=prefill`, on 16
  long prompts of 1,025 to 53,865 tokens equal to v0.0.17-beta's in every bit; TP4_FITQ: on both FITQ maps every case's
  logits have the SHA-256 of v0.0.17-beta's executable: golden 54 (54 of 54 on K3, 54 of 54 on the hybrid, 7,969
  positions a map); long54even (54 of 54 on K3, 54 of 54 on the hybrid, 6,853 positions a map); long54 (54 of 54 on K3,
  54 of 54 on the hybrid, 6,751 positions a map); long54even with --fitq_prefill_form=0 (54 of 54 on K3, 54 of 54 on the
  hybrid, 6,853 positions a map); all at 32K of context with 2,048-row chunks and `--rows=8,6`; each of 6 starts held
  exactly the sessions and rows of the start's fit and answered one user: K3 at 1M on the static pool: 2 sessions at
  1,024 rows by default, 1 session at 2,048 rows with `--concurrency=single`; K3 at 1M on the elastic pool: 8 sessions
  at 2,048 rows by default; hybrid at 1M on the static pool: 2 sessions at 1,024 rows by default, 1 session at 2,048
  rows with `--concurrency=single`; hybrid at 1M on the elastic pool: 8 sessions at 2,048 rows by default (2 on thin
  steps (`--rows=8,6`) and 4 on BATCH from eight rows); one user with `--concurrency=single` ran thin steps on a program
  of six rows beside the one of eight (`--rows=8,6`) on both maps, each T=0 text of MIA's three prompts equal to
  v0.0.17-beta's; the default starts at 1M and 64K ran BATCH from eight rows, as in v0.0.17-beta; PP5's session counts
  at 1M to 64K; the README's speed tables; PP5's 1M gates on the original weights, against v0.0.17-beta in the same
  lease (four 1M prompts at once on the release executable alone, without an error). T=0 and seeded T=1 texts equal
  v0.0.17-beta's, 8 of 8 each (4 of 4 at four streams), and so do the 1M prompt's T=0 text and Fraser's fixed-nonce T=0
  text.
- **GPU, on development executables whose changes are all in the release:** prompt chunks that hold a short prompt's and
  a long prompt's rows (43 of 43 prompts' last rows equal in every bit), the attention core's row form and the ordered
  expert tiles on the CMP cards, the screened head (its tokens equal on 14,400 rows, six streams and answers held to a
  schema), the image queue, the exchanges' priority, one exchange for the nucleus, the program of six rows on both
  TP4_FITQ maps, the session folders and TP4_FITQ's starts with the new session counts. VALIDATION.md names each.
  TP4_FITQ's longer list of starts ran on a development executable (SHA256
  `8ff156b315466b212ec9c230d3233d378edbf40b2c7472340f10887277013324`, source `f62c4132`), not on the release executable;
  VALIDATION.md has each start and why the list stands for the release.

## v0.0.17-beta

Anemone v0.0.17-beta reads prompts faster, above all several at once, reads large images several times faster, holds
more sessions in the same memory, and keeps streams going while a session file moves to or from the disk. It also fixes
a fault of v0.0.16-beta and older releases at the server's end that could damage a saved session: read the first entry
below if you use `--session_directory`. Checkpoint 1214 is served on PP5 and TP4_FITQ as before; maps and packs are
unchanged and need no new download.
### Fixed in v0.0.17-beta
- **Stopping the server while a session file still moved.** If the server was stopped while a session file was still
  being written or read, and that file needed more than 30 seconds after the stop, v0.0.16-beta and older releases could
  lose the session being saved, or save one session's tokens with another session's state, so that after the restart
  that conversation continued with wrong answers. The end now sees every moving session file through before it writes
  the sessions it keeps. The fault was reproduced only in a test with a shortened wait, never seen on real cards.
- **A disk that does not answer no longer holds up the other sessions.** Session files are read and written beside the
  steps; a file of which no byte moves for `--session_file_limit_seconds` (default 10) is given up, and the server
  neither saves nor loads until the folder answers again. Raise the limit for a network folder (see the limits below). A
  file that does not close well (a full network folder) no longer counts as saved. A session directory that others can
  write is refused before the weights are read, not after.
- **A full session folder keeps the right files.** Earlier files of one long session go before other sessions' files,
  and after a restart the oldest file goes first. A request no longer takes a slot whose session is not saved yet while
  another save runs.
- **A new prompt no longer stops the pipeline on PP5.** A prompt without images made every step in flight land first.
### Faster in v0.0.17-beta
Figures of v0.0.16-beta's release executable in brackets.
- **Cold prompts on PP5**: a cold 50,000-token prompt is read at 5,310 tok/s (4,632), one of 1,046,528 tokens has its
  first token after 232.8 (259.8) s. Two changes with the same bits: the attention's softmax runs once a row
  (`--core_softmax_once=1`) and index scans use fewer, larger blocks (`--index_scan_segments=256`).
- **Several prompts at once on PP5** (`--prefill_shared_chunks=1`, PP5's default for `serve`): a chunk holds the next
  rows of several prompts, not of one, and a prompt's end no longer stops the pipeline. With 6 sessions of 1M, 24
  prompts of 2,093 tokens sent six at a time are done after 11.9 s (28.6 s), 48 prompts of 522 tokens after 8.0 s (15.3
  s); of four prompts of 2,093 tokens sent at once the last has its first token after 2.35 s (3.54 s), and a lone one
  after 0.75 s (1.07 s). The answers are the same. Six conversations whose follow-up turns share chunks with new prompts
  are all done after 20.1 s (v0.0.16-beta: 29.4 s), and their first prompts have their first token after 5.1 s (10.7 s);
  five such conversations beside a prompt of 30,000 tokens are done after 22.6 s (35.1 s).
- **Cold prompts on TP4_FITQ**: a cold 50,000-token prompt is read at 4,674 tok/s (3,705) with the K3 map and at 4,667
  tok/s (3,751) with the hybrid map, one session of 1M (`--concurrency=single`). The experts' operands are computed once
  a row, and the attention's softmax runs once a row; both keep the bits. The experts' products of a prompt run over two
  INT8 planes instead of FP16 (`--fitq_prefill_form=1`, the default on both maps): not the same bits, see the known
  limitations. The default start, two sessions with 1,024-row chunks, reads the same prompt in 12.1 s on the K3 map and
  12.2 s on the hybrid map (v0.0.16-beta's default, one session: 13.5 s and 13.3 s).
- **Images**: the encoder works in blocks of 128 rows (`--image_wide_blocks=1`, same bits). A picture of 1,344 x 1,344
  has its first token on PP5 after 0.76 s (3.40 s).
- **A conversation with images keeps its beginning** when a further image comes (`--image_prefix=1` on PP5 and
  TP4_FITQ): only what follows the last known image is read.
- **Streams beside a session file**: the longest pause of a stream while another session's file of 1.15 GB loads is 58
  to 64 ms on PP5 and 59 to 60 ms on TP4_FITQ with the K3 map; 140 to 144 ms and 186 to 190 ms in the same build without
  the change.
- **More sessions.** Memory the CUDA driver kept for its kernels goes back to the cards before the fit
  (`--kernel_stack_release=1`). PP5 with `--session_slots=max` holds 11 sessions of 512K (10), 25 of 128K (24) and 32 of
  64K (31); 1M stays at 6. TP4_FITQ with the K3 map holds 7 of 256K (6). Both published TP4_FITQ maps, whose layer
  scales are now held once a layer (`--fitq_layer_input_scales=1`), hold two sessions of 1M by default (one before). Two
  users at once get 271.0 / 234.3 / 146.8 tok/s each on the K3 map (200.7 / 174.1 / 100.4 with v0.0.16-beta's
  `--session_slots=2`) and 262.3 / 226.2 / 143.5 on the hybrid map (196.7 / 155.3 / 93.5), in the order structured /
  code / prose. With images (`--tp_images=1`) the start keeps one session. The elastic pool (`--session_pool=elastic`)
  at 1M holds 15 sessions on the K3 map (5 before) and 14 on the hybrid map (4) with `--concurrency=single`, and 8 on
  both (5 and 4) with `--concurrency=multiple`.
### New in v0.0.17-beta
- **`--focus=ttft` on PP5** gives the prompt nearest its end three chunks a turn (`--prefill_lead_chunks=3`): of two
  cold prompts of 53,865 tokens sent at once, the first answers after 13.9 s instead of 19.3 s, the second after 19.7 s
  instead of 19.5 s.
- **`--image_tokens=N`** caps the prompt tokens of every image, and `detail: "low"` in a request is honoured.
  Transparent pixels are read over a near-white ground.
- **`--index_keys_fp4=1`** (off by default; changes results slightly) keeps index keys in 68 bytes instead of 256: PP5
  holds 7 sessions of 1M instead of 6. Against FP16 keys on long prompts (PP5, original weights, 2,050 to 27,900
  tokens): mean KL 0.012 nats, the same most likely token at 96.7 % of the positions, NLL 0.3255 -> 0.3381. One session
  decodes as before (105.3 tok/s behind 395,881 tokens, 105.5 with FP16 keys).
- **`--session_host_copy=1`** with `--session_pool=elastic` (TP splits, off by default) now holds each session's copy
  once in host memory, not once a card: about 12.5 GiB instead of 50 for four sessions of 1M (calculated).
- `/metrics` counts prompts that lost a long kept beginning (`anemone_prefix_lost_requests_total`).
### Measured on checkpoint 1214
On the reference machine on 22 December 2026, on the release executable, original weights on PP5 and the published maps
on TP4_FITQ, through the same client and prompts as v0.0.16-beta's measurements, T=0, thinking off; v0.0.16-beta's
release executable in brackets. The README has every column and the exact settings.

| Original PP5 on 1214 | v0.0.17-beta (v0.0.16-beta) |
| --- | ---: |
| One stream at 1M, structured / code / prose (tok/s) | 248.3 / 173.3 / 140.9 (248.6 / 173.4 / 141.0) |
| Six streams at 1M, all: structured / code / prose (tok/s) | 890.8 / 549.1 / 457.5 (892.1 / 538.5 / 457.2) |
| Fraser at 1M, one stream; six streams, all (tok/s) | 195.5 (198.6); 540.9 (493.1) |
| Cold 50K prompt: first token (s) | 9.42 (10.80) |
| 64K sessions, 32 streams (31), all: structured / code / prose (tok/s) | 897.4 / 585.8 / 452.5 (897.0 / 575.2 / 452.7) |
| 1M prompt (1,046,528 tokens): first token (s); then decode (tok/s) | 232.8 (259.8); 105.6 (105.5) |
| Four 1M prompts at once: prefill together; then one stream's decode, mean of the four (tok/s) | 4,505; 75.2 (4,030; 77.6 in v0.0.16-beta's release check, 22 December) |
| Fraser at 512K, 10 nonces: decode, median (tok/s) | 199.4 (200.1) |
| One decoder beside a cold 54K prompt; the prompt (tok/s) | 65.2; 4,697 (68.4; 4,063) |

| TP4_FITQ on 1214 | Hybrid map | K3 map |
| --- | ---: | ---: |
| One stream at 1M (`--concurrency=single`), structured / code / prose (tok/s) | 384.5 / 332.8 / 189.4 (383.2 / 330.5 / 188.2) | 405.6 / 345.4 / 211.5 (399.8 / 345.7 / 211.2) |
| One stream at 1M (`--concurrency=single`), Fraser (tok/s) | 278.8 (278.5) | 283.3 (291.0) |
| Cold 50K prompt (`--concurrency=single`): first token (s) | 10.72 (13.34) | 10.70 (13.50) |
| Two sessions of 1M, all: structured / code / prose (tok/s) | 515.6 / 400.6 / 282.4 (388.4 / 280.0 / 186.2) | 532.3 / 414.1 / 290.9 (395.9 / 301.9 / 199.9) |
| Most 64K sessions (8), all: structured / code / prose (tok/s) | 1,055.5 / 842.3 / 572.9 (1,045.4 / 841.7 / 570.0) | 1,086.0 / 869.3 / 679.1 (1,088.1 / 871.5 / 677.2) |
| Most 64K sessions (8), all: Fraser (tok/s) | 470.2 (443.4) | 484.8 (449.1) |
### Limits of v0.0.17-beta
- **Follow-up turns can stream more slowly on PP5 while other prompts are read.** With `--prefill_shared_chunks=1` a
  turn begins sooner and the conversations end sooner, but a stream's own tokens come more slowly beside the other
  prompts' larger chunks: in the run of six conversations above 56 tok/s instead of v0.0.16-beta's 63, and beside a
  prompt of 30,000 tokens 56 instead of 73. `--prefill_shared_chunks=0` reads one prompt a chunk.
- **One decoder beside a cold prompt on PP5** runs a little slower for a shorter time: beside a prompt of 53,862 tokens
  it gets 65.2 tok/s instead of 68.4, and the prompt is read in 11.5 s instead of 13.3 s.
- **TP4_FITQ's prompt arithmetic changed** (`--fitq_prefill_form=1`). Against the official weights' logits on 152
  prompts of 525 to 43,728 tokens (9,064 positions) both maps stay within the limits set before the run. The same first
  choice: 96.56 % on the K3 map (96.50 %) and 96.71 % on the hybrid map (96.88 %); KL 0.0243 (0.0268) and 0.0233
  (0.0244) nats; NLL 0.2126 (0.2141) and 0.2113 (0.2113). `--fitq_prefill_form=0` gives v0.0.16-beta's arithmetic.
- **Exact details in very long prompts.** Asked for single figures and records hidden in 109K to 887K tokens, neither
  the original weights nor a TP4_FITQ map finds all of them, and their order changes with the text. See
  `docs/models/deepseek_v41_flash/SERVING.md`.
- Large images are still misread at times; no fault of the engine's image path was found (`docs/USAGE.md`).
- Saved sessions that hold images are read cold after the update. On PP5, sessions with text alone load as before.
  Sessions that v0.0.16-beta saved on TP4_FITQ are not continued by default: the prompt experts' arithmetic changed, so
  every start takes another folder below `<session_directory>/v5` and reads the prompts again. `--fitq_prefill_form=0`
  goes on from the old folder where the start still takes the same chunk rows, step form (thin or BATCH) and expert
  rotation: at 512K, for one, the default does. At 1M the default now holds two sessions, so v0.0.16-beta's folder needs
  `--concurrency=single --fitq_prefill_form=0`; USAGE.md lists the other starts and their options. Remove an old folder
  only when no start of the release you run prints it.
- With `--shared_prefix_tokens` and two sessions, the second computes a shared beginning that nobody loads (up to 0.68 s
  on its first token), as in v0.0.16-beta.
- TP4_FITQ and TP4_A4NX at T=0: a prompt that goes on from 64 or more kept tokens may give another text than the same
  prompt read cold, as in v0.0.16-beta; `--prefix_reuse=0` reads every prompt cold (not with `--session_directory`).
- TP4_PRO, TP4_EXL3 and TP4_A4NX read a short prompt sent again whole where fewer than 64 of its tokens are kept
  (`--prefix_reuse_tokens`; not measured on checkpoint 1214).
- TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX stay unqualified on 1214.
- TP4_FITQ with `--wide_rows=0` and `--rows=2` to `7`, which no default takes: the index scans shared by the cards write
  past their buffer, as in v0.0.16-beta. No answer is known to have changed; give `--tp_index_share=0` with them.
- TP4_FITQ with `--fitq_shared_operand_rows=0` or `--fitq_decode_k_order=0`, `1` or `2`: prompts are then computed in
  FP16, as with `--fitq_prefill_form=0`, so these are other bits than the default's, though `--help` calls them the
  same. Give such a start a `--session_directory` of its own.
- `--session_directory` on a network folder that sends a file only when it is closed: set `--session_file_limit_seconds`
  above the largest session file's size divided by the link's speed (2.65 GB at 1 Gbit/s take about 21 s; 60 is safe).
  With the default 10 a longer save is given up there, and a stop of the server loses what is not saved yet, which
  v0.0.16-beta kept.
- When a session file that no longer moves is given up, every stream pauses once for up to 0.2 s.
- `--safetensors_dir` is read without digests of its own; startup prints the digests of the pack the folder converts to.
### Release check of v0.0.17-beta
The release executable (SHA-256 `bfe7999e39b91f48e73a845badeb6f60bf465f486c66c13e2f0addbf7b85bef3`, source
`e9852cb319f06db08334c790e894b9f02dab4b25`, which prints `Anemone v0.0.17-beta`) was built on the reference machine
(`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after that source change
only documentation.
- **CPU** (`env -i`, `HOME` an empty folder, no visible GPU): the whole `make check` passed at the release source: 211
  host programs in each of the release, debug, thread and profile builds, 18 python test programs, the lints, 1,017
  header compilations, cppcheck and clang-tidy (0 findings), the second model's build and the audit of 135 CUDA modules.
  The server-profile parser check passed 7 of 7 on the release executable.
- **GPU, on the release executable:** PP5's logits on golden 54 and on 16 long prompts of 1,025 to 53,865 tokens equal
  to v0.0.16-beta's in every bit; TP4_FITQ: on both FITQ maps (K3 and hybrid) every case's logits have the SHA-256 of
  v0.0.16-beta's executable: golden 54: 54 of 54 cases on K3 and 54 of 54 on the hybrid (7969 positions a map),
  long54even with --fitq_prefill_form=0: 54 of 54 and 54 of 54 (6853 positions a map); on the default, INT8 prefill,
  those of the executable whose quality was measured, long54even: 54 of 54 and 54 of 54, long54: 54 of 54 and 54 of 54;
  all at 32K of context with 2,048-row chunks; every one of 19 starts held the sessions of the host fit and answered its
  requests; at 1M of context K3 on the static pool: the default 2 sessions at 1,024 rows, --concurrency=multiple 2
  sessions at 1,024 rows, --concurrency=single 1 session at 2,048 rows; K3 on the elastic pool: --concurrency=single 15
  sessions at 1,024 rows, --concurrency=multiple 8 sessions at 1,024 rows, the default 8 sessions at 2,048 rows; hybrid
  on the static pool: the default 2 sessions at 1,024 rows, --concurrency=multiple 2 sessions at 1,024 rows,
  --concurrency=single 1 session at 2,048 rows; hybrid on the elastic pool: --concurrency=single 14 sessions at 1,024
  rows, --concurrency=multiple 8 sessions at 1,024 rows, the default 8 sessions at 1,024 rows; the README's speed
  tables; PP5's 1M gates on the original weights, against v0.0.16-beta in the same lease (four 1M prompts at once on the
  release executable alone, without an error). T=0 and seeded T=1 texts equal v0.0.16-beta's, 8 of 8 each (4 of 4 at
  four streams), and so do the 1M prompt's T=0 text and Fraser's fixed-nonce T=0 text.
- **GPU, on development executables whose changes are all in the release:** chunks shared by several prompts on PP5
  (every live row of the state and 32 of 32 answers equal; 173 of 173 answers of conversations equal), the prompt's
  checkpoint on its last step (58,976 state blocks equal), the image encoder's wide blocks, conversations with images,
  session files beside streams on PP5 and TP4_FITQ, the kernel stack release, `--index_keys_fp4` and the look-ups in
  prompts of up to 887,429 tokens. VALIDATION.md names each.

## v0.0.16-beta

Anemone v0.0.16-beta decodes faster on PP5 with a smaller draft, reads cold prompts faster on PP5, decodes faster on
TP4_FITQ with eight streams at 64K and holds more TP4_FITQ sessions at `--session_slots=max` at 256K, at 512K and on the
elastic pool. With new options, off by default, short requests can pass a long prompt in the queue and sessions share a
common beginning. Checkpoint 1214 is served on PP5 and TP4_FITQ, as in v0.0.15-beta; its maps and packs are unchanged
and need no new download.
### Fixed in v0.0.16-beta
- **Saved sessions on the TP splits with one slot.** A TP split's serve of one session read prompts in other chunks than
  a serve of several (`--prefill_prompt_chunks` 0 against 1), and the chunks are part of a session folder's identity:
  one slot and two slots saved into different folders, and a restart with another slot count found none of its sessions.
  One slot now reads as several do, and the folder is the same where both starts take the same prompt rows: on TP4_FITQ
  K3 with `--exl3_expert_rotation=3 --wide_rows=1024` the next turn of a 5,741-token conversation read 5,730 tokens from
  the saved session after a restart from one slot to two (none before). Another number of slots can still take another
  rung of TP4_FITQ's fit ladder, or BATCH, and so another folder: at 1M the default start reads 2,048-row chunks with
  one slot and 1,024-row chunks with two. The start prints its rung. The sessions v0.0.15-beta saved on a TP split (one
  slot, several slots, and BATCH) are in folders v0.0.16-beta does not read, except on TP4_PRO with several slots:
  remove the old `<session_directory>/v5/<identity>` folders by hand, but keep any that a v0.0.16-beta start names as
  its own. PP5's session folders keep v0.0.15-beta's identity, and its saved sessions are found as before.
- **A long prompt's T=0 answer no longer depends on a short beginning kept from the request before it.** A new prompt
  that shared only its first few tokens with the slot's last prompt kept them, and the rest was read by other prefill
  programs than a cold read: on the TP splits the T=0 text could then differ from the cold one. On the TP splits a kept
  beginning shorter than `--prefix_reuse_tokens` (default 64 there) is now read again, except on TP4_FITQ where a short
  prompt's kept tokens hold its cold read's bits; PP5 and PP5_A4NX keep any kept beginning (default 0), since there it
  gives the cold read's bits. On TP4_FITQ K3 one slot gave the same 58,715-token prompt two T=0 texts, set by the
  request before it (2 kept tokens made by a 1,207-row or a 19-row prefill); at 64 it gives the cold text after either.
  On TP4_FITQ a short prompt (up to 64 tokens) sent again goes on from its kept tokens where they hold its cold read's
  bits, so v0.0.15-beta's speed stays: MIA's code prompt, eight streams of 64K together, gives 841.7 (799.5) tok/s on
  the hybrid map and 871.5 (835.3) on K3 (v0.0.15-beta in brackets). An answer's tokens may be drawn in the target
  head's other form (a step of one row in one run, beside drafts in the other), about 2 millionths of a logit's size
  apart, so a near tie at T=0 could go the other way; 400 of 400 T=0 texts were those of a serve with
  `--prefix_reuse=0`. TP4_PRO, TP4_EXL3 and TP4_A4NX now read a short prompt sent again whole, where v0.0.15-beta went
  on from its kept tokens (not measured on checkpoint 1214; `--prefix_reuse_tokens=0` brings that back). On PP5 five
  prompts, three times each at 0 and at 64, have the same texts, and a repeated short prompt answers in 0.015 to 0.018 s
  (0.042 to 0.055 s read again).
- **TP4_FITQ's static fit keeps the step graphs' room.** At 3 x 512K on K3 the start left 10 MiB on card 0 and some
  steps ran without their graphs. The fit ladder now counts the graphs.
- **A saved session that keeps fewer tokens than `--prefix_reuse_tokens` is not loaded.** Loaded, it counted as none
  kept and the turn loaded it again, with no end (found by the release review in code new in this release, as are the
  next four).
- **Shared beginnings:** a slot that loads a session is compared under that session's own namespace, a slot that saves
  one no further than its save holds, and a beginning that fails alone (no host memory for a paused session) no longer
  stops the server.
- **Held calls:** a listed value that a longer one goes on from with `<` (`List` beside `List<int>`) can end; a calls
  block written in the reasoning stays reasoning; in the text before held calls every spelling of the marker that the
  tolerant reader takes is refused, and no JSON string or key in a call holds one; a call whose parameters' object form
  cannot fit gets a 400.
- **`--session_host_copy` beside `--tp_pipeline_overlap=1` or a decode lane:** each side queues its cards' copy and a
  discarded session resets it, so a session in a reused slot no longer comes back with the former session's units.
- **`--tp_index_share` on a TP stage of 8 rows or fewer:** `--placement=tp4_fitq --wide_rows=0 --session_slots=1` starts
  at 1M again (the gather refused the thin program at layer 2).
- **A full session folder keeps saving.** A folder indexes at most 64 snapshots, and v0.0.15-beta did not keep the 65th;
  now it takes the place of the least recently used one, which is removed.
- **Images of waiting requests** stay within 8 GiB of host memory together: a request that would pass that gets a 503
  with `Retry-After`, as with a full queue.
- **Also:** `--safetensors_dir` with a map refuses a map whose pack does not end in `.anemone` (it was read from the
  pack instead); the growing elastic pool no longer pauses a session to make room for a command that has ended, and
  `/metrics` counts its steps (`anemone_pool_*_total`).
### Faster in v0.0.16-beta
- **PP5's draft is smaller** (`--draft_quantized_embedding=1`, `--draft_quantized_head=1`, now PP5's defaults for serve
  and generate). The draft's copy of the embedding is held in int8 with one scale a row, and its heads in 4 bits; the
  verified output does not change. One stream decodes MIA's structured / code / prose prompts at 248.6 / 173.4 / 141.0
  (236.1 / 171.8 / 126.1) tok/s, six streams at 892.1 / 538.5 / 457.2 (783.7 / 489.9 / 408.7) in all (6 sessions of 1M,
  release executable, v0.0.15-beta in brackets).
- **PP5 cuts a lone session's round in two steps** (`--draft_round_steps=2`, now in PP5's base): one stream decodes
  MIA's three prompts at 169.8 tok/s (160.8 with one step), 48 prompts at 141.8 (135.3) at T=0 and at 130.4 (125.2) at
  T=1, every text the same (a development executable without the smaller draft); while a second session decodes or reads
  its prompt, rounds are not cut.
- **PP5 reads cold prompts faster** (`--span_core=1`, and `--dense_staged=16` on the CMP cards, now taken by PP5 and
  PP5_A4NX). At 6 sessions of 1M a cold 54K prompt's first token comes after 11.39 s (12.41 s with both off), and one
  stream of MIA decodes as fast (174.1 tok/s; the first release candidate). The logits are the same bits as
  v0.0.15-beta's on golden 54 and on 16 long prompts of 1,025 to 53,865 tokens.
- **TP4_FITQ shares the indexer's rows over the ranks** (`--tp_index_share=1`, TP4_FITQ's default): on K3 at 1M one
  stream decodes at 176.2 tok/s after 121,048 tokens (173.6 without), 207.3 after 503,261 (198.7) and 184.7 after
  983,882 (171.6), every text the same; short prompts as before (239.0 against 239.4 tok/s after 2,307 tokens).
- **More TP4_FITQ sessions at `--session_slots=max`.** BATCH steps with the experts rotated by layer
  (`--exl3_expert_rotation=3`, new in BATCH's set: other bits than v0.0.15-beta's, every logit within 4e-6 of its size
  against thin steps, texts equal) now serve where they hold more sessions than the fit ladder's step: 3 sessions of
  512K (1 in v0.0.15-beta) and 6 of 256K (3), and with `--session_pool=elastic` 8 of 1M (5 on K3, 4 on the hybrid map),
  8 of 256K (3 and 2) and 8 of 64K (5 and 4). 1M on the default static pool is unchanged. On K3 three streams at 512K
  decode 250.5 tok/s together (187.8 on the two sessions of the ladder's step, `--concurrency=single`), and four on the
  elastic pool at 1M 268.9 (186.4).
- **Short requests can pass a long prompt** (`--queue_overtakes=N`, off by default, among one user's requests): on
  TP4_FITQ K3 with one slot, six 19-token questions were sent behind a 58,715-token prompt: with `--queue_overtakes=4`
  the first four had their first tokens after 1.8 to 2.5 s (19.4 to 20.0 s without), the last two waited for the long
  prompt, and its own came 1.16 s later (19.96 s).
- **TP4_FITQ reads Engram tables on disk by step** (`--engram_step_io=1`, now its default): on K3, three cold prompts of
  53.7K tokens in 14.06 to 14.13 s from disk (13.91 to 13.94 s from RAM; one prompt by rows 593.4 s).
### New in v0.0.16-beta
- **Shared beginnings** (`--shared_prefix_tokens=N` with `--session_directory`, off by default): sessions that begin
  with the same N tokens compute them once; a prompt whose beginning is on its way waits for it in place of computing
  it. Sessions of different API users, or that send an identity of their own, share only with `--cache_scope=1`, as in
  these measurements. On PP5, four sessions of 22K-token prompts that share 15.8K tokens
  (`--shared_prefix_tokens=4096`): the slowest first token of the first wave after 12.61 s (19.44 s without); on
  TP4_FITQ K3, four sessions: median 13.05 s (17.79), slowest 15.08 s (19.82); every text the same. On PP5 a loaded
  beginning gives the same bits as a cold read; on the TP splits it is in the sums' order of a kept prefix (the answers
  were equal in every test).
- **The Messages API takes Claude Code's requests** (`/v1/messages` with `--anthropic_messages=1`, off by default), with
  forced, strict and single calls: Claude Code completed 3 of 3 client tasks through it (6, 6 and 7 turns).
- **Forced tool calls held to their schema** (`tool_choice` required or a named tool, strict tools and
  `parallel_tool_calls: false`, with and without reasoning, and the Messages API's `any` and `tool`: 204 forced answers
  on PP5 and TP4_FITQ K3, none misfit).
- **`--session_host_copy=1`** with `--session_pool=elastic` (off by default) keeps a copy of each session in pinned host
  memory; a session that `--session_pool_growth` pauses then moves out in about half the time (K3, four sessions of
  15,489 tokens: 44.9 and 42.3 ms against 94.3 and 77.2 ms; back in 24.2 ms against 27.4 ms; every text the same). Four
  slots of 1M on K3 pin about 50 GiB of host memory.
- **`--decode_lane=N` on TP4_FITQ** (off by default): the decoders' steps run on a second queue of each card. On K3 with
  four sessions of 256K and `--prefill_decode_share=12`, beside one cold prompt of 53,862 tokens one decoder runs at
  30.3 tok/s (25.8 without the lane at the default share 20) while the prompt is read, and the prompt's first token
  comes 17.40 s (17.27 s). At the default share 20 the lane's prompt comes about 10 % later (19.18 s against 17.32 s,
  two sessions of 512K), and the hybrid map gained nothing. Decoding alone is 0.2 to 0.4 % slower, so it stays off.
- **`--tp_images=1`** (off by default) reads images on TP4_FITQ, TP4_EXL3 and TP4_A4NX, on thin steps alone (refused
  with `--batch_rows` or `--decode_lane`, and on TP4_PRO). On TP4_FITQ K3 golden 54 gives the same bits with and without
  it, and decoding is about 0.9 % slower with it on.
### Measured on checkpoint 1214
On the reference machine on 21 and 22 December 2026, on the release executable, original weights on PP5 and the
published maps on TP4_FITQ, through the same client and prompts as v0.0.15-beta's measurements, T=0, thinking off;
v0.0.15-beta's published figures in brackets (for the 1M prompt, Fraser at 512K and the decoder beside a cold prompt,
its release executable measured again in the same lease). The README has every column and the exact settings.

| Original PP5 on 1214 | v0.0.16-beta (v0.0.15-beta) |
| --- | ---: |
| One stream at 1M, structured / code / prose (tok/s) | 248.6 / 173.4 / 141.0 (236.1 / 171.8 / 126.1) |
| Six streams at 1M, all: structured / code / prose (tok/s) | 892.1 / 538.5 / 457.2 (783.7 / 489.9 / 408.7) |
| Fraser at 1M, one stream; six streams, all (tok/s) | 198.6 (184.0); 493.1 (458.0) |
| Cold 50K prompt: first token (s) | 10.80 (11.73) |
| 64K sessions, 31 streams, all: structured / code / prose (tok/s) | 897.0 / 575.2 / 452.7 (798.4 / 481.6 / 402.4) |
| 1M prompt (1,046,528 tokens): first token (s); then decode (tok/s) | 260.7 (286.3); 105.5 (90.3) |
| Four 1M prompts at once: prefill together; decode in all (tok/s) | 4,030; 141.8 (3,659; 134.5 in v0.0.15-beta's release check, 20 December) |
| Fraser at 512K, 10 nonces: decode, median (tok/s) | 200.0 (186.0) |
| One decoder beside a cold 54K prompt; the prompt (tok/s) | 68.9; 4,064 (71.9; 3,683) |

| TP4_FITQ on 1214 | Hybrid map | K3 map |
| --- | ---: | ---: |
| One stream at 1M, structured / code / prose (tok/s) | 383.2 / 330.5 / 188.2 (387.3 / 330.1 / 188.1) | 399.8 / 345.7 / 211.2 (404.3 / 344.5 / 211.1) |
| One stream at 1M, Fraser (tok/s) | 278.5 (273.2) | 291.0 (286.3) |
| Cold 50K prompt: first token (s) | 13.34 (13.32) | 13.50 (13.47) |
| Two sessions of 1M, all: structured / code / prose (tok/s) | 388.4 / 280.0 / 186.2 (387.7 / 280.1 / 186.2) | 395.9 / 301.9 / 199.9 (401.6 / 301.2 / 199.7) |
| Most 64K sessions (8), all: structured / code / prose (tok/s) | 1,045.4 / 841.7 / 570.0 (1,016.1 / 799.5 / 544.7) | 1,088.1 / 871.5 / 677.2 (1,056.5 / 835.3 / 605.9) |
| Most 64K sessions (8), all: Fraser (tok/s) | 443.4 (421.1) | 449.1 (434.7) |
### Limits of v0.0.16-beta
- Large images are often read wrongly, on PP5 and on the TP4 splits (as in v0.0.15-beta). From about 766 prompt tokens
  of an image, 1 or 2 of 3 answers read it wrongly on PP5 and on K3 (by its size, not by the split); the vision tower is
  verified only up to 39 x 39 and 42 x 216 patches.
- A picture's transparency is dropped (as in v0.0.15-beta): the colour stored under its transparent pixels shows, often
  black, so dark text on a transparent ground is not seen.
- A conversation that gains an image reads its whole history and all its images again (as in v0.0.15-beta): on PP5 the
  turn that brings the sixth 1920 x 1080 screenshot (7,339 tokens in all) has its first token after 18.96 s.
- If the disk behind `--session_directory` stops answering, every session waits for it (as in v0.0.15-beta).
- With `--shared_prefix_tokens` and two sessions, the second computes a shared beginning that nobody loads (up to 0.68 s
  on its first token).
- `--span_core=1` (PP5's default) sizes two prefill scratch arrays on each of cards 0 to 2 for a 64-row span: about 40
  MiB more a card at 512K (68 MiB at 1M), fixed per card and growing with `--context_tokens`. PP5 at 512K therefore fits
  10 sessions (11 in v0.0.15-beta); 6 sessions of 1M fit as before. `--span_core=0` gives the session back and reads a
  cold 54K prompt about 0.75 s slower.
- At `--session_slots=max` on TP4_FITQ where BATCH holds more sessions (256K and 512K, and with `--session_pool=elastic`
  64K, 256K and 1M), one stream decodes about 1 to 2 % slower and a cold prompt's first token comes about 2 s later than
  on the fit ladder's step (K3, 1M elastic: 186.8 -> 184.9 tok/s, 13.51 -> 15.49 s for 50K tokens).
- TP4_FITQ and TP4_A4NX at T=0: a prompt that goes on from 64 or more kept tokens may give another text than the same
  prompt read cold, as in v0.0.15-beta; `--prefix_reuse=0` reads every prompt cold (not with `--session_directory`).
- TP4_PRO, TP4_EXL3 and TP4_A4NX read a short prompt sent again whole where fewer than 64 of its tokens are kept
  (`--prefix_reuse_tokens`; not measured on checkpoint 1214); TP4_FITQ goes on from them where they hold its cold read's
  bits.
- Some of TP4_FITQ's 64K texts differ from v0.0.15-beta's: BATCH steps rotate the experts by layer (every logit within
  4e-6 of its size against thin steps); they equal v0.0.16-beta's 1M texts.
- TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX stay unqualified on 1214; PP5_A4NX's new defaults (`--span_core`,
  `--dense_staged`) ran on no 1214 map.
- `--safetensors_dir` is read without digests of its own; startup prints the digests of the pack the folder converts to.
### Release check of v0.0.16-beta
The release executable (SHA-256 `10895067119666726bfa98314f961737816cf7945715db6292c6c9e700217283`, source
`e982ee3a49444838e4bc42684dbe67f5397012fb`, which prints `Anemone v0.0.16-beta`) was built on the reference machine on
21 December 2026 (`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after
that source change only documentation and two test programs.
- **CPU** (`env -i`, `HOME` an empty folder, no visible GPU): at the release source 209 of 209 host programs in each of
  the release, debug, thread and profile builds and 18 of 18 python test programs. Its lints and clang-tidy named bare
  numbers, a pointer conversion and a private header in two test programs; `3c745a14` corrects them, and there the
  lints, 1,005 header compilations, cppcheck and clang-tidy (0 findings), the second model's build, the audit of 133
  CUDA modules and the two programs in all four builds passed. The server-profile parser check passed 7 of 7 on the
  release executable.
- **GPU, on the release executable:** PP5's logits on golden 54 and on 16 long prompts of 1,025 to 53,865 tokens equal
  to v0.0.15-beta's in every bit; both TP4_FITQ maps' golden 54 equal to v0.0.15-beta's, also at 1M with the index share
  on K3; the start with 8 rows or fewer; the README's speed tables; PP5's 1M gates on the original weights, against
  v0.0.15-beta in the same lease (four 1M prompts at once on the release executable alone, without an error). T=0 and
  seeded T=1 texts equal v0.0.15-beta's, 8 of 8 each (4 of 4 at four streams), and so do the 1M prompt's T=0 text and
  Fraser's fixed-nonce T=0 text.
- **GPU, on development executables whose changes are all in the release:** TP4_FITQ's short prompts sent again against
  `--prefix_reuse=0` (400 of 400 T=0 texts), long54even on both maps, BATCH against thin steps (24 of 24 texts on each
  map), each new PP5 default against v0.0.15-beta's value, held calls (204 forced answers), shared beginnings, queue
  overtakes, the Messages API and Engram's step reads. VALIDATION.md names each.

## v0.0.15-beta

Anemone v0.0.15-beta corrects long prompts on the TP4 splits of a map (TP4_FITQ, TP4_EXL3, TP4_A4NX), keeps decoding
fast while another session's long prompt is read, fits TP4_FITQ's 1M sessions at wider prompt chunks, serves the
original weights from an unmodified Hugging Face folder and moves saved sessions faster, with digests. Checkpoint 1214
is served on PP5 and TP4_FITQ, as in v0.0.14-beta; its maps and packs are unchanged and need no new download.
### Fixed in v0.0.15-beta
- **Long prompts on TP4_FITQ, TP4_EXL3 and TP4_A4NX.** Every release up to v0.0.14-beta had this fault on these splits
  (TP4_EXL3 since v0.0.2-alpha, the first one; TP4_A4NX and TP4_FITQ since they came). When a prompt had more than 6,381
  newly read tokens and an even number of tokens in all, the wide chunks within its last 6,381 tokens each computed one
  compressed attention entry a layer from a wrong row. The answers stayed fluent but were not exactly the map's.
  Measured on v0.0.14-beta (TP4_FITQ, hybrid map) against the corrected logits over 26 such prompts of 8,224 to 27,900
  tokens (3,269 positions): mean KL 0.0068 (largest 0.41), another first choice at 86 positions, at none of which the
  model was confident (p >= 0.90). The distance to the original weights' logits does not change measurably (KL 0.0450 ->
  0.0446): the map's quantization moves them more than the fault did. Of five free answers behind such prompts four had
  another text. BATCH serves of these splits read long prompts in the same chunks and were affected too. PP5, TP4_PRO,
  the TP2 splits and shorter or odd-length prompts were not. If you stay on an earlier release, start these splits with
  `--tp_pool_chunk=0`: prompts are then read a little more slowly. The golden sets could not show the fault: their
  prompts have at most 452 tokens, and the long set made for this release had odd lengths alone. A second long set with
  even lengths, long54even, now covers it.
- **Two sessions of 1M on TP4_FITQ.** `--context_tokens=1048576 --session_slots=2` was refused. The fit ladder now has a
  step that holds them, with 1,024-row chunks, on both 1214 maps. Two streams of short requests give 206.8 tok/s in all
  on the hybrid and 219.0 on K3, the waits between answers included; a single answer decodes at 254.1 and 268.4 tok/s
  after its first token (one run each).
- **`usage.cached_tokens`** (and `reused_tokens` and `/metrics`) counted kept prompt tokens that were then read again.
  It now counts only those that were not. The answers were right.
- **A shorter prompt's warm repeat** no longer runs its whole prompt again after the slot had held a longer one. On a
  server with 1M of context a 2,600-token prompt, sent again after its slot had held one of 19,914 tokens, has its first
  token after 0.019 s on PP5 (1.21 s before) and 0.016 s on TP4_FITQ (1.60 s before).
- **An image on a TP4 split** is refused with 400, code `images_not_supported`, before anything is downloaded, where
  v0.0.14-beta answered 500.
- **Saved sessions name their weights.** Two checkpoints or two maps with one `--session_directory` could load each
  other's sessions; each now has its own folder (`<directory>/v5/<identity>/`), and `--session_directory_mib` bounds
  each folder, no longer the whole directory. On the TP splits the settings that choose a prompt's chunks (one slot or
  several, the step of the fit ladder) choose the folder too, so a changed start may find none of its saved sessions.
  Sessions saved by earlier releases are neither loaded nor deleted: remove `<directory>/v4/*.snapshot` by hand.
- **One failed request no longer stops the server.** An error that concerns one command ends that command; the server
  refuses further requests only when a card or the engine itself failed, and `/health` then always says so.
- **Saved sessions are kept** when a server cannot use them: longer than its context, or not read or loaded for want of
  memory or descriptors or after a card's or a drive's error. Of the files it cannot use it deletes only damaged ones;
  the size bound still removes the least recently used.
- The elastic session pool keeps one whole context backable on every card, leaves the step graphs their room by rows and
  context, and its 503 says whether the prompt or `max_tokens` is too long.
### Faster in v0.0.15-beta
- **PP5 decodes beside a prompt** (`--decode_lane=2`, now PP5's default). The decoders' steps run on a second queue of
  each card and pass other sessions' prompt chunks. On the pipeline splits alone (PP5, PP5_A4NX); the TP splits refuse
  the option. On PP5's default start, beside one cold prompt of 53,862 tokens, one decoder runs at 72.3 tok/s
  (v0.0.14-beta 8.0) and three at 188.4 together (35.6); the longest pause a decoder sees is 41 ms (782), and 79 ms
  beside three (635). The prompt is read at 3,697 tok/s beside one decoder (3,147) and at 3,050 beside three (2,974).
  The texts are the same; 0 turns it off. Many prompts that arrive together wait longer for their first tokens, because
  decode steps pass them. 31 short prompts sent at once on a 64K serve, one run each, v0.0.14-beta in brackets: 31
  different ones, new to the server, 3.55 s in the median (2.79), at 322 tok/s in all (309); the same 31 sent again 0.16
  s (0.11); 31 copies of one prompt sent again 0.08 s (0.05), at 846 tok/s in all (808).
- **PP5 drafts for checkpoint 1214**: seven positions for greedy requests and five for requests with a temperature, the
  depth chosen by the expected tokens a second, from 1214's own acceptance counts (`--draft_block=7`,
  `--draft_sampled_block=5`, `--draft_policy=2`). Against v0.0.14-beta's draft settings in the same build, 48 prompts of
  six kinds, the reading of the prompts included: one stream 130.3 -> 135.4 tok/s at T=0 and 123.2 -> 125.1 at T=1; six
  streams at T=1 317.4 -> 319.4, and with `--concurrency=multiple` 337.5 -> 349.1 at T=0 and 312.8 -> 323.4 at T=1.
  Every text is the same. Decode speed after the first token by kind, one stream at T=0, eight prompts each: structured
  213.9 -> 238.5, tool calls 199.8 -> 221.4, code 168.2 -> 177.3, math 169.1 -> 175.8, chat 114.5 -> 117.9, multilingual
  120.5 -> 123.2. Some requests lose. At T=1 one stream of tool calls goes from 195.3 to 194.0; with six streams math
  goes from 439.9 to 420.1, code from 443.6 to 431.4, structured from 675.1 to 662.6 and tool calls from 672.1 to 664.3,
  while chat and multilingual gain. At T=0 single prompts can lose: the README's structured prompt goes from 248.8 to
  236.1 tok/s and its code prompt from 182.8 to 171.8. The default goes by split, so PP5 takes this draft with
  checkpoint 1017 too, where it was not measured.
  `--draft_block=5 --draft_positions=5 --draft_policy=1 --draft_session_acceptance=6` gives v0.0.14-beta's draft back.
- **TP4_FITQ at 1M reads prompts in 2,048-row chunks** (where a start does not fit, as at 1M, the fit ladder first tries
  `--exl3_expert_rotation=3`, which levels the cards' weights; `--tp_compact_scratch=1` is now TP4_FITQ's default).
  First token of a cold 50K prompt with the hybrid map 17.4 -> 13.3 s, with K3 17.3 -> 13.5 s. Decoding changes little
  but for code on the hybrid map, whose new text accepts fewer drafts: structured / code / prose 387.1 / 371.9 / 186.7
  -> 387.3 / 330.1 / 188.1 tok/s; in one development build a step takes 15.9 ms with both settings. The rotation adds
  the cards' parts in another order, so texts may differ from v0.0.14-beta's. Quality on golden 435 is level (KL
  0.018484 against 0.018528 on the hybrid, 0.020474 against 0.020575 on K3). On prompts of 2,049 to 27,901 tokens (6,751
  positions) KL is 0.041508 against 0.040891 on the hybrid, with 7 confident flips against 3, and 0.048378 against
  0.048522 on K3, 7 against 8; the same prompts at even lengths (2,050 to 27,900 tokens, 6,853 positions) give 0.040059
  with 6 flips and 0.047032 with 9. `--exl3_expert_rotation=0 --wide_rows=512` gives v0.0.14-beta's rotation and chunks.
- **The TP4 splits of a map decode beside a prompt by time** (`--prefill_decode_share=20`): as many decode rounds follow
  a prompt's chunk as take 20 % of the time, so the prompt is read more slowly. K3 map, four sessions of 1M in an
  elastic pool, beside a cold 54K prompt: one stream goes from 3.7 to 23.1 tok/s and the prompt from 3,534 to 2,976.
  Hybrid map, a BATCH serve of the same sessions: one stream from 7.7 to 25.3 tok/s, the prompt from 3,102 to 2,698.
  Default for BATCH serves and for thin serves of several sessions, also on TP4_EXL3 and TP4_A4NX, where it runs the
  same code and was not measured; a start with one session, as the default at 1M, has no second stream. 0 reads prompts
  fastest.
### New in v0.0.15-beta
- **`--safetensors_dir=FOLDER`** serves the original weights from the published Hugging Face folder as it is: they are
  neither converted nor copied. The one other file needed is `tokenizer.bin`, made from the folder's `tokenizer.json` in
  seconds. 1214's 15,794 extents are the pack's, byte for byte; every golden 54 logit is equal. Ready at 1M on PP5 in
  54.7 s, 52.6 from the pack. [MODEL_FILES.md](docs/models/deepseek_v41_flash/MODEL_FILES.md) lists the files. Its
  Engram tables (about 203 GB) must fit in host RAM: on the reference machine PP5's start asks for about 227 GB of free
  memory and refuses with less; a pack can still leave them on disk.
- **Session files with digests**: a damaged file is deleted and the prompt computed. A saved 119,813-token prompt, sent
  again after its slot went to another session, has its first token after 0.109 s on PP5 and 0.149 s on TP4_FITQ's
  hybrid map (0.211 and 0.231 with the former loader).
- **JSON answers held to a schema** (`response_format`: `json_object` or `json_schema`; `text.format` in Responses). The
  server checks every token drawn and draws another from the same logits where one would leave the format, so an answer
  that fits by itself is token for token the one drawn from the same prompt without it. `json_schema` also writes the
  schema into the system message; `json_object` adds nothing, so say "JSON" in the prompt. On the release executable 480
  of 480 test answers fit on PP5 (400 by schema, 80 any object) and 200 of 200 by schema on TP4_FITQ's K3 map, at T=0
  and 1, with and without reasoning. The speed is the same (PP5 235.7 / 237.6 tok/s without the format, 236.1 / 236.6
  with it), and the other sessions' texts do not change because of it. Refused with 400: beside tools, for a schema
  keyword the server does not read ([USAGE.md](docs/USAGE.md) lists those it reads), and on servers with `--batch_rows`,
  `--head_screen=1` or `--original_head_offload=1`. An answer that cannot be kept to its format ends with the code
  `response_format_unmet`. A token drawn again takes at most about 0.12 s, whatever the schema.
- **`--session_pool_growth=N`** (off by default; with `--session_pool=elastic`, on the TP splits alone) reserves a
  request's prompt and N tokens instead of its whole limit, and pauses the youngest session in host memory when the pool
  runs out.
- **`--attention_pool_fp4=1`** now also on the TP4 splits of a map: 1,532 MiB a card for a session of 1M in place of
  3,372. Off by default: it is lossy, and on TP4_FITQ one session decodes structured / code / prose at 331.5 / 278.1 /
  133.0 tok/s with it and 339.8 / 299.9 / 145.2 without.
- **64 requests wait by default** (16 before), and without a key file one user may fill the queue.
- The TP4 map splits take any four class-80 cards without `--card_order`.
- TP4_FITQ also loads maps whose gate and up inputs are coded with a rotation of 1,024. The map chooses it; there is no
  option.
- `--session_pool=elastic --session_slots=max` now takes BATCH also where more than 8 sessions fit (thin steps before).
- Startup names the checkpoint of a pack it knows, and `/v1/anemone/stats` counts the pool's pauses and the tokens drawn
  again.
- **`--draft_round_steps=2`** (off by default, PP5) cuts a lone session's round into two steps that follow each other
  through the cards. One stream 137.2 -> 141.1 tok/s at T=0 and 128.3 -> 131.9 at T=1 (18 prompts); two streams lose,
  224.7 -> 218.0 and 210.8 -> 203.0; six stay level, 342.6 -> 341.2 and 320.7 -> 320.3. Every text is the same.
- Off by default and not yet measured in a live serve: `--draft_quantized_head` and `--head_screen`. With the second,
  five sessions of 1M fit on PP5 in place of six.
- Tools: `session_isolation_check.py` checks on a running server that sessions stay apart; the long golden sets long54
  and long54even.
### Measured on checkpoint 1214
On the reference machine on 20 December 2026, on the release executable, through the same client and prompts as
v0.0.14-beta's measurements, T=0, thinking off; v0.0.14-beta's release executable in brackets. The README has every
column and the exact settings.

| Original PP5 on 1214 | v0.0.15-beta (v0.0.14-beta) |
| --- | ---: |
| One stream at 1M, structured / code / prose (tok/s) | 236.1 / 171.8 / 126.1 (248.8 / 182.8 / 120.7) |
| Six streams at 1M, all: structured / code / prose (tok/s) | 783.7 / 489.9 / 408.7 (828.4 / 488.4 / 394.0) |
| Fraser at 1M, one stream; six streams, all (tok/s) | 184.0 (171.9); 458.0 (438.4) |
| Cold 50K prompt: first token (s) | 11.73 (11.83) |
| 64K sessions, 31 streams, all: structured / code / prose (tok/s; v0.0.14-beta on its published layout-L4 command) | 798.4 / 481.6 / 402.4 (831.4 / 517.0 / 391.1) |
| 1M fill (1,046,528 tokens): first token (s) | 286.1 (285.8) |
| Decode after the 1M fill (tok/s) | 90.5 (89.9) |
| Four 1M prompts at once: prefill together; decode in all (tok/s) | 3,659; 134.5 (3,681; 131.9 in v0.0.14-beta's release check, 15 December, executable `ec753bc6` with its code) |
| Fraser at 512K, 10 random nonces: decode, median (tok/s) | 185.8 (174.5) |

| TP4_FITQ on 1214 | Hybrid map | K3 map |
| --- | ---: | ---: |
| One stream at 1M, structured / code / prose (tok/s) | 387.3 / 330.1 / 188.1 (387.1 / 371.9 / 186.7) | 404.3 / 344.5 / 211.1 (403.9 / 344.3 / 211.9) |
| One stream at 1M, Fraser (tok/s) | 273.2 (285.3) | 286.3 (289.2) |
| Cold 50K prompt: first token (s) | 13.3 (17.4) | 13.5 (17.3) |
| Cold 128K prompt: first token (s); decode after it (tok/s) | 33.4; 131.0 (43.4; 121.4) | 33.8; 120.8 (43.3; 127.1) |
| Two sessions of 1M, all: structured / code / prose (tok/s) | 387.7 / 280.1 / 186.2 (refused) | 401.6 / 301.2 / 199.7 (refused) |
| Most 64K sessions | 8 (6) | 8 (7) |
| Most 64K sessions, all: structured / code / prose (tok/s) | 1,016.1 / 799.5 / 544.7 (816.4 / 637.8 / 452.8) | 1,056.5 / 835.3 / 605.9 (948.1 / 764.4 / 533.3) |
| Most 64K sessions, all: Fraser (tok/s) | 421.1 (393.1) | 434.7 (408.6) |

- **Two TP4_FITQ sessions of 1M** share the cards: together they decode about as much as one alone (the thin steps at 1M
  take one session each), so each runs at about half the speed.
- **The gates** (layout L4, production's command; v0.0.15-beta without its `--draft_block=5 --draft_positions=5`, so
  each release with its own draft settings): T=0 and seeded T=1 texts equal v0.0.14-beta's, 8 of 8 each (4 of 4 at four
  streams), and so do the 1M prompt's T=0 text and Fraser's fixed-nonce T=0 text. Fraser at 512K takes 4.92 tokens a
  step (4.51).
### Limits of v0.0.15-beta
- The TP splits serve no images. Use PP5 for images.
- TP4_FITQ and TP4_A4NX at T=0: a prompt that goes on from kept tokens may give another text than the same prompt read
  cold. It depends on how the kept tokens were read, in thin steps or in a chunk, not on the words that followed them.
  `--prefix_reuse=0` reads every prompt cold; it cannot be used with `--session_directory`.
- With thin steps (the default at 1M) a logit on the TP4 splits of a map can differ in its last bits between a step of
  one row and a step of more rows, by up to 4 millionths of its size (0.0008 measured), so with the draft and with the
  load; a near tie may then give another token. v0.0.14-beta does the same. `--tp_head_mma=0` gives the same bits at
  every width and beside other requests (one stream 202.6 tok/s against 206.1, one run each). BATCH serves always take
  the same head.
- TP4_FITQ's fit ladder also starts three sessions of 512K on the K3 map, with as little as 10 MiB left on one card.
  Three streams ran there without a fault; `--session_slots=2` leaves more room.
- TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX stay unqualified on 1214. The TP4_EXL3 and TP4_A4NX part of the long-prompt
  fix is shown by the shared code and its card test, not by a run on a map of those splits.
- `--safetensors_dir` is read without digests of its own; startup prints the digests of the pack the folder converts to.
### Release check of v0.0.15-beta
The release executable (SHA-256 `7030b8b1c83a159b5e78862db660f0b6d702442bcaa2a32a861b419b868b361b`, source
`9806971d17e8cf96a94d101b3e4658ac93dd3ce1`, which prints `Anemone v0.0.15-beta`) was built on the reference machine on
20 December 2026 (`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after
that source change only documentation.
- **CPU:** every part of `make check` passed at the release source (`env -i`, `HOME` an empty folder, no
  visible GPU): 208 of 208 host programs in each of the release, debug, thread and profile builds; 1,002 header
  compilations; 133 CUDA modules; the lints and 17 of 17 python test programs. The server-profile parser check passed 7
  of 7 on the release executable.
- **GPU, on the release executable:** PP5's 1M gates against v0.0.14-beta in the same lease (four 1M prompts at once on
  the release executable alone; 6 sessions of 1M ready in 54 s); the README's speed tables; PP5's logits on golden 54
  equal to v0.0.14-beta's in every bit; both TP4_FITQ maps at the default 1M start, with the logits of the executable
  that was scored; 680 of 680 answers held to a JSON format.
- **GPU, on development executables whose changes are all in the release:** the long-prompt fix against the serial
  reference (18 of 18 captures), golden 435, long54 and long54even, the decode share and the draft settings.
  VALIDATION.md names each.

## v0.0.14-beta

Anemone v0.0.14-beta serves checkpoint
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (revision
`8108c1f4`) on GPU splits PP5 (original weights) and TP4_FITQ (a FITQ map encoded from the 1214 pack). 1214 has 1017's
architecture, file names and tokenizer tables; its weights and encoder differ. TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX
are unqualified on 1214: TP4_PRO would load the 1214 pack (PP5's two files) but has no 1214 gate or measurement, and no
EXL3 or A4NX map of 1214 exists. The identity baseline is checkpoint 1214's: the 1214 release54 golden,
made on the exact PP5 route by v0.0.13-beta's release executable, which v0.0.14-beta gives byte for byte (54 of 54, run the day of the release).
On 1214, PP5's T=0 and seeded T=1 texts equal v0.0.13-beta's, 8 of 8 each, and one stream decodes structured / code /
prose at 250.3 / 183.3 / 121.1 tok/s (250.5 / 183.6 / 121.2 on v0.0.13-beta's executable). Checkpoint 1017 serves as
before on every split.
### Changes in v0.0.14-beta
- **Checkpoint 1214's model data.** `model-data/official-1214.sha256` (62 files, 510,310,748,806 bytes);
  `model_data.sh` takes the checkpoint first (`1017 OFFICIAL EXL3 DATA` as before with the word added, or
  `1214 OFFICIAL DATA`: its own hash lists, `outputs-1214.sha256` with the 1214 pack's SHA256 `8271b79e…`, no EXL3
  map). Profiles `original_1214` and
  `fitq_1214` in SERVER_PROFILE_COMMANDS.json serve from `--model_dir=/opt/anemone/data_1214` with
  `--model_alias=DeepSeek-V4.1-Flash-1214`.
- **Grounding markers in an assistant's text are control tokens.** The 8 grounding spellings (`<｜ref｜>`, `<｜/ref｜>`,
  `<｜box｜>`, `<｜/box｜>`, `<｜point｜>`, `<｜/point｜>`, `<｜polygon｜>`, `<｜/polygon｜>`) in an assistant's content,
  reasoning and call argument keys and values are trusted spans, as 1214's `tokenize_prompt` makes them (and as 1017's
  whole-prompt encoding gave them); in system, user and tool text and in tool definitions they stay text. One rule for
  both checkpoints: no knob. The golden captures feed token IDs, so no golden changes; no live-matrix prompt holds the
  spellings.
- **Checkpoint provenance in the tools.** A FITQ encode records its native pack (header digest and bytes) and
  `make_virtual_pack.py` refuses a FITQ sidecar whose encode recorded another pack (a sidecar written before
  v0.0.14-beta records none and is not checked). A golden's case metadata names its checkpoint (a golden without one is
  1017's) and `golden_capture_score.py` refuses a capture of another checkpoint's pack; an EXL3 or FITQ map capture now
  needs `--descriptor` (the map's descriptor). New `tools/golden/make_golden_root.py` makes a golden root from a free
  pass and a teacher-forced pass of `anemone capture` on one pack.
- **Top-5 agreement, confident flips and KL p99 in the golden scores.** `golden_score.py` reports, in full and compact
  mode, how often the golden's top-1 is among the candidate's 5 highest logits and the two top-5 sets' mean overlap
  (`top5`), and the confident flips (`confident_flips`, the FITQ evaluator's and the TensorFold cards' measure): of the
  positions whose golden top-1 probability is at least 0.90 (`--confident-probability`, inclusive), those whose
  candidate top-1 is another token, with their count and their percent of the confident positions;
  `golden_capture_score.py` pools both over a capture and adds the KL's distribution over every position
  (`kl_golden_candidate_distribution`, or `kl_top_k_tail_distribution` with `--compact`). The earlier fields are
  unchanged. The 1214 quality table (KL mean/p99, NLL, ΔNLL, perplexity, top-1, top-5 and confident flips for the PP5
  exact control, PP5 balanced and TP4_FITQ) came after the release: GOLDEN_METRICS.md.
- **Front-end golden format 2.** A template golden of format 2 holds 1214's `tokenize_prompt` span IDs, which the
  template's span IDs must equal on every prompt; `make_front_end_golden.py` takes either encoder (1017's git blob
  3c7c357d, format 1; 1214's 0aad4176, format 2) and adds `tokenize_prompt`'s test conversations and each grounding
  marker in every place. It renders each conversation as the template's contract reads a request: a developer
  message is a system message, and request tools go on an empty system message put first when the first message is
  no system message (the generator had put them on that message, where the encoder drops them, and recorded a
  developer message as refused: 12 spellings of 4 conversations differed on the first 1214 golden, as on an earlier
  1017 golden). The 1214 front-end goldens (1214's encoder, revision `8108c1f4`):
  tokenizer 6,336 texts (2,343,582 IDs), template 368 spellings of 128 conversations (73 refused, 295 span IDs
  compared); `ds41f_front_end_golden_test` passes both on the debug and release builds (0 differ) and fails their
  copies with one ID changed. The image-chat golden is 1017's, unchanged, for both checkpoints: its cases are
  synthetic images whose prompts hold no grounding spelling, 1214's `inference/image_processor.py` changes only its
  prompt tokenization (`tokenize_prompt`, falling back to `tokenizer.encode`), whose IDs equal 1017's on such prompts,
  and `tokenizer.bin` is the same bytes; it is not made again on 1214 (`make_image_chat_golden.py` would run the
  checkpoint's `image_processor.py`).
- **Docs.** Every measurement in the manuals is labelled as checkpoint 1017's where it is; the 1214 values are below or
  in GOLDEN_METRICS.md.
- **The version.** `--version` prints `Anemone v0.0.14-beta`.
### Measured on checkpoint 1214
On the reference machine, through the same client, prompts and settings as v0.0.13-beta's measurements (T=0, thinking
off), PP5 at 6 sessions of 1M with v0.0.13-beta's release executable in brackets on the same command in the same lease.
The MIA rows (structured, code and prose answers; one stream the median of five runs, four streams of three) ran on the
release executable on 15 December 2026. The 1M, four-1M and Fraser rows and the identity ran on 15 December 2026 on the
executable `ec753bc6` (sources `031a8e98` to `464b51ed`), whose code is the release's: it differs from the release
executable only in its GNU build ID and the two version digits (22 bytes). The 1M rows are one run each: they vary by up
to about 20 % between runs.

| Original PP5 on 1214, 6 sessions of 1M | v0.0.14-beta (v0.0.13-beta) |
| --- | ---: |
| One stream, structured / code / prose (tok/s) | 250.3 / 183.3 / 121.1 (250.5 / 183.6 / 121.2) |
| Four streams, all: structured / code / prose (tok/s) | 823.5 / 467.1 / 391.2 (822.8 / 467.6 / 394.2) |
| 1M fill (1,046,528 tokens): first token (s) | 284.0 (283.9) |
| Decode after the 1M fill (tok/s) | 89.7 (89.8) |
| Four 1M prompts at once: prefill together; decode in all (tok/s) | 3,681; 131.9 (not run) |
| Fraser at 512K, 10 random nonces: decode, median (tok/s) | 170.5 (175.8) |

- **Identity:** T=0 texts 8 of 8 equal to v0.0.13-beta's and seeded T=1 (top_p 1) texts 8 of 8 (4 of 4 at four
  streams); the MIA texts equal v0.0.13-beta's at one and four streams, one text a kind over every run and stream;
  the 1M prompt's T=0 text and the Fraser fixed-nonce T=0 text equal. Four 1M prompts at once: 4 of 4 complete, first
  tokens 1,133.4 to 1,137.3 s, the first one's text its lone run's. Ready in 235 s (page cache cold).
- **The Fraser gap** follows the tokens a step over the random nonces, 4.43 against 4.55.
- **Against checkpoint 1017** (v0.0.12-beta's release executable: 247.9 / 190.6 / 129.6 tok/s at one stream, the
  README's v0.0.12-beta table): 1214 runs at 1017's step rate, and code and prose decode slower because 1214 accepts
  fewer drafts a step (prose 1.80 against 2.04, on v0.0.13-beta's executable, 14 December 2026): the DSpark head and its
  draft policy were tuned on 1017. Structured's text is the same on both checkpoints.
- **Smoke:** the `original_1214` profile on 14 December 2026, 12 of 12 requests (text, Engram, thinking, tool calls, an
  image, drafted prose, code and JSON), every answer v0.0.13-beta's (the tool-call IDs aside); TP4_FITQ on the published
  1214 hybrid map, 11 of 11 text requests on both executables.
- **After the release (1214):** the release54 golden identity on exact PP5 (54 of 54), the quality scores of PP5 balanced
  and TP4_FITQ (GOLDEN_METRICS.md) and TP4_FITQ's speeds (README.md).
### Limits of v0.0.14-beta
- The TP splits serve no images: their programs run without vision, and an image request gets HTTP 500, as on
  v0.0.13-beta (a 4xx refusal is a v0.0.15 item). Use PP5 for images.
- On 1214, PP5 decodes code and prose slower than on 1017 at the same step rate: fewer drafts are accepted a step
  (Measured); a DSpark policy for 1214 is a v0.0.15 item.
- Breaking for scripts: `model_data.sh` needs the checkpoint word; `golden_capture_score.py` needs `--descriptor` for a
  map capture.
- `make_pack.py convert --reference OFFICIAL` still executes the checkpoint's `inference/engram.py` for the Engram
  hashing constants; a reference-free path is a v0.0.15 item.
### Release check of v0.0.14-beta
The release executable (SHA-256 `764ccbe3d61976a13ca5964f9640c520f34445cefd7cae2ccd35a4ad048faa9e`, source
`a424ceec35883a3ca7b8998adfc56c79c5fe22dc`, which prints `Anemone v0.0.14-beta`) was built on the reference machine on
15 December 2026 (`make -j32 release` in a clean export of that source, `env -i`, no visible GPU). The commits after
that source change only documentation.
- **CPU:** every part of `make check` passed in one attempt (`env -i`, `HOME` an empty folder, no visible GPU) at source
  `d29ad66f`, whose tree differs from the release source's only in two Python tools and their tests (`fitq_ldlq.py`
  and `golden_capture_score.py`, after the review; at the release source `make lint` and `make python_tests` passed
  again): host tests 198 of 198 in the release, debug, thread and profile builds and 128 in the model-less
  build; the header check; cppcheck and clang-tidy; the lints and the python tests (the scorers' confident-flip and
  top-5 tests among them).
- **Repro and server profiles:** the release executable is a clean-export build (`git archive`) of the release source;
  the export of `464b51ed`, before the version commit, built `ec753bc6`, and the release executable differs from it
  only in its GNU build ID and the two version digits (22 bytes). The server-profile parser check passed 7 of 7 on the
  release executable.
- **GPU:** on the executable `ec753bc6` (Measured): PP5's identity with v0.0.13-beta on 1214, the 1M, four-1M and
  Fraser gates, the smoke requests; the MIA rows on the release executable.
- **Card tests:** not run again: the kernel code is v0.0.13-beta's.

## v0.0.13-beta

Anemone v0.0.13-beta publishes its own FITQ model,
[anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw](https://huggingface.co/anoane/DeepSeek-V4.1-Flash-1017-fitq-hybrid-3.0bpw):
the in-tree encoder's best map at exactly the byte budget of the public v3 map, served on GPU split TP4_FITQ (R&D,
opt-in, lossy). TP4_FITQ now serves one session of the full 1M context: its fit ladder finds the wide rows that fit. The
FITQ decode call's operands and combine are reworked with the same bits, and `--fitq_decode_integer_sums` (new) sums its
gate/up slices as exact integers; value 5 is TP4_FITQ's set for `--exactness=fast` with `--category=code`. The elastic
session pool (`--session_pool=elastic`, opt-in on the TP splits) admits requests by their live tokens and gives a slot's
granules back at its next command's first step (see Limits). On TP4_A4NX's 2.2 bpw map 5 sessions of 1M fit
(v0.0.12-beta 4). The defaults keep v0.0.12-beta's bits: golden release54 at 6 rows, 54 of 54 on each of six splits
(TP4_FITQ at v0.0.12-beta's 512K fit with `--wide_rows=1024`). Where the startup fit now picks another knob set
(TP4_A4NX at 1M), the 1M fill's T=0 text follows that set; at the same settings and request history it is
v0.0.12-beta's.
### Changes
- **The published FITQ model.** The routed experts of 34 of the 40 MoE layers in FITQ 1.0 codes, in Anemone's EXL3
  layout (36 files, 163,070,325,018 bytes, each file's SHA-256 in `SHA256SUMS`), served with the official checkpoint
  at the v3 map's 434,862,387,200 bytes and layer widths; layers 9, 24-26, 28 and 29 keep their original experts.
  Recipe: block LDLQ on a 502-conversation self-calibration capture across six domains joined with an earlier capture,
  the card beam search, then an end-to-end row-scale refit (the model card gives the build commands:
  `make_hybrid.py`, then `make_virtual_pack.py --original-layers 9,24-26,28,29`; the map rebuilt from the published
  files alone has the measured map's served bytes, segments, sources and descriptor, apart from the map's own name and
  the two JSON files' SHA-256). Its quality against v3 at equal bytes, on three sets that are not combined
  ([FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md#measured-quality)):
  - **Engine dev set** (1,385 windows, 707,735 positions, scored on TP4_FITQ against the original model's PP5 output,
    KL over the reference's 64 most likely tokens and a tail bin): KL 0.05750 against v3's 0.05579 (A4NX 3.0 0.06712,
    at its own bytes on TP4_A4NX), top-1 agreement 92.045 % against 92.221 %, NLL 1.746614 against 1.750802. v3 leads
    on KL and top-1, the published model on NLL.
  - **fresh92 held-out half** (46 sequences, 61,328 positions; the encoder's own BF16 forward with full-vocabulary KL;
    the set that chose this map among the cycle's candidates): KL 0.033447 against 0.044179, top-1 94.914 % against
    94.037 %.
  - **Public golden corpus** (381 held-out cases, 58,531 positions, full vocabulary against the exact model): KL
    0.027879 against 0.029063 (-0.001184 ± 0.000593), NLL 0.100696 against 0.100088 and top-1 97.041 % against
    97.084 %, both at noise. A4NX 3.0: 0.037615, 0.111031 and 96.504 %.
- **FITQ map tools.** `fitq_index.py` lists a map's records in the order its row scales follow; `fitq_sidecar.py
  --srow --srow-index` writes float32 refit row scales into the sidecar with no FP16 rounding; `srow_transfer.py`
  carries a refit onto partly re-encoded records; `map_plan_check.py` checks a map against the TP4 stage plan's width
  rules on the CPU before any card is used.
- **TP4_FITQ at 1M: the fit ladder.** Where a TP split's settings hold not even one session of the context (or fewer
  than `--session_slots` asks for), the split's fit ladder is tried before the refusal: the first rung whose trial
  plan holds the sessions, and none of whose keys the command gives, runs the command again in the same process, and
  the line before the rerun names the rung (an explicit `--wide_rows` keeps the refusal). TP4_FITQ's rungs:
  `--wide_rows=1024` (with `--tp_router_gather_rows=512`, then without), `--wide_rows=512`, then each with
  `--tp_replicated_embedding=0`. A default serve at 1M runs one session at 512 wide rows, at 512K one at 1,024 rows.
  v0.0.12-beta's serve refused 1M on this map unless given `--wide_rows=512`; its own fit was one session of 512K at
  1,024 rows. The 512 wide rows cost prefill: a 50K cold prefill runs at 2,863 tok/s on the published model at 1M
  against 3,359 at v0.0.12-beta's 512K fit (Measured); keeping 1,024 rows at 1M is a v0.0.15 item. A rung keeps the
  outputs of prompts within one chunk; a longer prompt's chunks follow the rung's rows, so under the exact recipe the
  ladder never changes the width.
  - `--focus=prefill` opens its ladder with the four-way rotation, `--exl3_expert_rotation=1 --tp_draft_layers=1`, which
    holds 2,048 rows at 1M (the unrotated odd layers take the rank pair's other chunk): on the v3 map (R&D build, 13 Dec
    2026) a 1,046,554-token first token after 291.4 s, and decode after it 104.9 tok/s (v0.0.12-beta's release
    executable at 1,024 rows without the embedding replicated: 337.6 s, 12 Dec 2026); it changes the TP sum order and
    costs one-stream decode 5 to 7 %, so it is a rung only, never taken under the exact recipe.
  - `--focus=decode` serves its 1M session at `--wide_rows=1024 --tp_replicated_embedding=0 --tp_draft_layers=0`, the
    draft's layers dropped to fit (the startup line says so): decode after a 1,046,559-token fill 118.3 tok/s against
    109.2 at 512 rows, first token 34 s sooner (single runs with these knobs on v0.0.12-beta's release executable,
    12 Dec 2026). It also inserts `--prefill_decode_rows=2048 --prefill_decode_rounds=1`: a decode round between a
    prompt's chunks, a cap equal to the wide rows, so the same bits; beside two cold 50K prompts a decoding stream ran
    2.50-2.77 tok/s against 1.43-1.69 (65,536 x 3 thin slots, 14 Dec 2026).
  - A BATCH serve chosen with `--concurrency=multiple` that holds fewer than 2 sessions takes the split's BATCH rungs
    (`--tp_draft_layers=0`, then with `--tp_replicated_embedding=0`): 2 sessions at 256K and 512K, 1 at 1M.
- **The TP4 draft reads rank 0's own embedding.** On TP4_EXL3, TP4_A4NX and TP4_FITQ rank 0 is both the embedding
  card and the result card; its draft now reads rank 0's `embed.weight` instead of a 1,262.5 MiB copy (the same
  bytes). Rank 0 gains 1,262.5 MiB; ranks 1 and 3 bind on TP4_FITQ and TP4_EXL3, so no session count changes there.
  TP4_PRO's result card is the PRO, which keeps its copy.
- **Front steps from per-card launchers on TP4_FITQ** (`--tp_parallel_launch=2`, the split's default; 0 elsewhere).
  Value 1 took a 50K first token in 15.08 s against 15.23 (256K, 2,048 rows) and 13.50 against 13.54 (1M,
  focus=prefill), and decoded 0.25 to 0.4 % slower: graph launches from four threads took 1.65 ms a call against 0.18
  in turn. Value 2 launches a front (prefill) step's groups from the launchers and decode's graph steps in turn. The
  same launches reach each card in the same order: the same bits.
- **`--tp_router_gather_rows`** (new, default 1024): a wide step's half of at least N rows scores its router a quarter
  of its rows a rank and gathers the scores. TP4_FITQ's 1,024-row rung carries 512: a 50K first token at 512K in
  14.59 s against 14.74, the same bits.
- **The fit line names each card's free memory**, as the fit read it (`; card free MiB at the fit 0: F ...`), and each
  card is read again before the arenas open: a card that lost more than the fit's slack plus 64 MiB since the fit
  refuses the start with a line naming the card and the shortfall, before any weight moves.
- **The elastic session pool** (`--session_pool=elastic`, opt-in, the TP splits only; PP5 refuses it; static stays the
default on every split and axis value). Each session's growing pool and key tiles are backed in 2 MiB granules of a
fixed virtual range as the session grows (`--session_pool_ahead`, default 8,192 tokens ahead of its furthest step), with
the static arena's layout, strides, programs and graphs, so the same kernels read the same addresses: the same bits (T=0
and seeded T=1 texts equal static's on every TP split at 1M). A request is admitted where its prompt and `max_tokens`
fit the free granules beside the other sessions' reserves; short of that the least recently used idle sessions are taken
back, then the request waits its turn, and one that cannot fit even alone gets 503 with the pool's message. What a slot
holds past its next command's kept tokens returns to the pool at that command's first step, or when the command ends
before one, on every TP split; what a taken-back session held returns at the next such point on any slot, or before a
session load, fork or save runs. A session taken back is dropped (its next turn prefills again) unless the serve has a
`--session_directory`, which spills it there first and loads it with the same bits (on /dev/shm a host-RAM spill). `GET
/v1/anemone/stats` counts `pool_sessions_reclaimed`, `pool_sessions_spilled`, `pool_spill_bytes`, `pool_spill_loads`,
`pool_held_requests` and `pool_held_ms`. `--session_pool_tokens` caps a card's pool (test only). The fit plans the
elastic slots by their first steps, not by the context, so at 1M the pool holds less than one context-length request on
three of the four TP splits (Measured, Limits).
- **FITQ decode kernels on TP4_FITQ, the same bits on the default path** (`--fitq_decode_integer_sums=0`):
  - a shared operand row's work spread over 8 CTAs, in calls of at most 16 rows (`--fitq_shared_operand_rows=2`, the
    new default; 1 is the fallback);
  - the lean products' passes at a compile-time constant count;
  - the combine's H128 lane levels as one FP64 add, with the combine's loads first;
  - from 8 rows the combine in lane groups: four (row, H128 block) tasks a block and 8 lanes a route, the routes
    summed in slot order (`--exl3_tc_group_combine`, default 1, on every decode TC MoE combine: TP4_EXL3, TP4_A4NX,
    TP4_FITQ and PP5_A4NX's A4NX layers; 0 is the fallback, a warp a route).
- **`--fitq_decode_integer_sums`** (new; 0 to 8; default 0):
  - 1: the gate/up sums of each scale group as exact integers, finished once in FP64; 2: 1 and the down's whole
    intermediate too;
  - 3 and 4: 1 and 2 with a gate/up form chosen for each call's rows and width, the same bits as 1 and 2. Their forms
    run two warps an H128 block up to 4 rows (`--fitq_decode_half_activation`, default 1), staged 16-byte down stores
    from 8 rows (`--fitq_decode_down_stash`, default 1), the quad sums' activations at six blocks a multiprocessor,
    the weight words loaded past L1 and the plain integer sums as one pass loop;
  - 5: 3 with the down arithmetic of TensorFold (Apache-2.0, design only; no upstream source included): the down's
    two slices summed in FP64 and rounded once to FP32 at every row. A row's bits do not depend on the call's rows
    (every 1..64..1 row sweep gave one digest at K2.5 and K3), and the four CMPs give the same bits (36 of 36 cells);
  - 6 to 8: research.
- **Value 5 on TP4_FITQ's code set.** `--exactness=fast` with `--category=code` adds `--fitq_decode_integer_sums=5`:
  code ran 2.4 % faster end to end at one stream, 3.9 % at four and 4.8 % at eight, with the same drafts accepted.
  Prose accepts fewer drafts at value 5 (1.509 against 1.891 a step at one stream) and ran 7.0 to 10.7 % slower, so
  every other category's fast set keeps 0, as do the balanced sets; exactness=exact stays held on TP4_FITQ. The loss
  is at noise against value 0 (Measured).

### Measured
On the reference machine on 14 December 2026 (UTC), the CMPs at their 150 W cap: measured on build 3f8b7ac0, its kernels
the release's. In brackets v0.0.12-beta's release executable (1cdf50c6), each build in the same lease (TP4_PRO's bracket
in a later lease the same day), through one client with the same prompts and settings (T=0, thinking off), at the
default 1M context with `--session_slots=max`: MIA's structured, code and prose answers at one, four and eight streams
(three runs); a 50K-token cold prefill (the median of three); a generator decoding while one or two other sessions read
50K tokens each; a fixed 1,046,556-token prompt's first token and the 256-token decode after it (one run each: such rows
vary by up to about 20 % between runs). Four identity prompts at T=0 and at seeded T=1 (top_p 1) give v0.0.12-beta's
texts, one stream and four, on every split with a bracket.

| At 1M, `--session_slots=max` | Original PP5 | TP4_EXL3, 2.68 bpw map | TP4_A4NX, 2.2 bpw map | TP4_PRO |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M; ready (s) | 6; 28 (6; 30) | 2; 48 (2; 51) | 5; 51 (4; 55) | 1; 34 (1; 33) |
| One stream, structured / code / prose (tok/s) | 248.1 / 190.7 / 129.6 (247.9 / 190.7 / 129.5) | 315.2 / 219.1 / 151.5 (314.9 / 219.3 / 152.6) | 378.4 / 258.1 / 186.6 (384.8 / 262.9 / 203.8) | 283.0 / 214.2 / 147.3 (284.2 / 214.8 / 147.0) |
| One stream, first token (ms) | 15 / 19 / 19 (15 / 19 / 19) | 15 / 17 / 17 (15 / 17 / 17) | 14 / 16 / 15 (14 / 15 / 15) | 16 / 20 / 20 (16 / 20 / 20) |
| Four streams, per stream (tok/s) | 205.1 / 143.6 / 106.9 (204.6 / 143.5 / 106.9) | 223.1 / 169.9 / 120.1 (223.0 / 169.7 / 120.1) | 192.3 / 134.1 / 107.0 (197.6 / 141.2 / 121.4) | 282.6 / 214.1 / 146.7 (283.8 / 214.4 / 146.9) |
| Four streams, all (tok/s) | 800.7 / 499.4 / 423.4 (798.7 / 500.5 / 422.7) | 438.8 / 295.4 / 238.5 (438.8 / 290.5 / 238.7) | 756.1 / 511.2 / 424.4 (777.4 / 525.1 / 481.1) | 280.2 / 200.5 / 146.0 (281.3 / 200.8 / 146.3) |
| Four streams, median first token (ms) | 41 / 44 / 42 (41 / 43 / 43) | 937 / 187 / 1,644 (938 / 187 / 1,644) | 39 / 41 / 39 (37 / 40 / 38) | 2,154 / 378 / 4,123 (2,147 / 378 / 4,122) |
| Eight streams, per stream (tok/s) | 135.4 / 99.4 / 71.4 (135.1 / 99.3 / 71.2) | 222.5 / 169.6 / 117.3 (222.5 / 172.0 / 117.2) | 166.1 / 114.5 / 83.3 (197.5 / 144.6 / 121.4) | 282.1 / 215.1 / 146.8 (282.4 / 214.2 / 146.9) |
| Eight streams, all (tok/s) | 680.9 / 452.9 / 363.8 (679.8 / 452.2 / 363.2) | 437.9 / 293.5 / 235.3 (437.9 / 292.2 / 235.5) | 718.5 / 492.9 / 386.5 (777.6 / 543.6 / 482.2) | 279.8 / 201.6 / 146.2 (280.0 / 200.8 / 146.4) |
| Eight streams, median first token (ms) | 39 / 59 / 60 (39 / 58 / 58) | 2,763 / 515 / 5,002 (2,763 / 514 / 4,996) | 49 / 52 / 50 (1,053 / 364 / 1,681) | 5,016 / 850 / 9,585 (5,008 / 854 / 9,589) |
| One stream, accepted drafts a step (of 5) | 4.96 / 3.70 / 2.04 (4.96 / 3.70 / 2.04) | 4.96 / 3.27 / 1.65 (4.96 / 3.27 / 1.65) | 4.96 / 3.09 / 1.76 (4.96 / 3.09 / 2.06) | 4.96 / 3.70 / 2.21 (4.96 / 3.70 / 2.21) |
| 50K cold prefill (tok/s) | 4,322 (4,314) | 3,238 (3,235) | 3,477 (3,747) | 933 (934) |
| A generator alone / during one 50K read (tok/s); the reader (s) | 93.3 / 9.2; 14.9 (93.3 / 9.2; 14.9) | 117.5 / 7.5; 16.6 (119.0 / 7.4; 16.5) | 124.7 / 8.0; 15.3 (139.6 / 8.4; 15.2) | 93.9 / - (93.9 / -) (one session: the reader waits) |
| During two 50K reads at once (tok/s); the readers (s) | 6.0; 23.4 / 23.3 (6.0; 23.4 / 23.3) | 7.2; 16.5 / 33.1 (7.2; 16.6 / 33.1) | 7.5; 30.5 / 30.6 (7.9; 30.3 / 30.3) | - (one session: the readers wait) |
| 1M fill (1,046,556 tokens): first token (s) | 284.2 (284.6) | 321.2 (321.1) | 303.3 (281.9) | not measured |
| Decode after the fill (tok/s); tokens a round | 77.3; 1.515 (77.2; 1.515) | 94.9; 1.652 (96.6; 1.662) | 126.8; 2.016 (134.3; 2.163) | not measured |
| The fill's T=0 text | equal | equal | differs (the fallback knobs; see below) | - |

Each cell is structured / code / prose where it holds three values. TP4_EXL3 ran the 2.68 bpw map
(`--exl3_unrated_map=1`, no quality claim): the reference machine's copy of the 2.9 bpw map was not available for
this release, so TP4_EXL3's default map was not measured. Its second reader waits for a session (2 sessions, one held
by the generator). TP4_PRO holds one session, so its streams and readers queue; its 1M fill was not measured.

TP4_A4NX holds 5 sessions where v0.0.12-beta held 4: the thin fit holds 5, its BATCH set alone fewer, so the serve runs
again on BATCH with the set's fallback knobs (`--wide_rows=1024`, no `--tp_draft_layers=1`, `--prefill_order=3`), where
v0.0.12-beta ran `--wide_rows=2048 --tp_draft_layers=1`. That set costs the rows above: prose drafts accepted 1.76 a
step against 2.06, the 50K prefill 3,477 against 3,747 tok/s at 1,024 wide rows against 2,048, the fill's first token
303.3 s against 281.9. The cost of the one- and four-stream rates is not isolated (the set or the build). The
v0.0.11-beta note that the 2.2 bpw map's BATCH set "holds 8 alone" applies at 65,536 tokens. TP4_A4NX's 1M T=0 fill text
is deterministic: two exact repeats gave the same text. It is the same on v0.0.12-beta and v0.0.13-beta at the same
settings and request history. It changes with `--wide_rows`/`--tp_draft_layers` and with the requests the server served
before it (a prefix-cache hit shifts the chunk plan), so compare 1M fills on a fresh server with the same settings.

TP4_FITQ on the published model and on the v3 map, each its default static 1M fit of one session at 512 wide rows,
with v0.0.12-beta's executable at its own fit (one session of 524,288 tokens, `--wide_rows=1024`) in brackets; the
last column is vLLM on the v3 weights and the same four CMPs:
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v4 (e024db92: vLLM 0.35.0 with the CMP
kernels of kprinssu/vllm-170hx), TP4 at 1,048,576 tokens (TP must divide the 64 heads, so the PRO stays idle; its
paged pool holds 1,214,129 tokens shared by its 4 sequences), its serve flags with DSpark 5 and the KV offload lowered
from its 32 GiB to 16 GiB, measured on 12-13 December 2026 with the same client and not measured again:

| TP4_FITQ, 1 session of 1M | Anemone, the published model | Anemone, v3 | vLLM 0.35.0, v3 weights |
| --- | ---: | ---: | ---: |
| Ready (s) | 43 (47) | 38 (38) | |
| One stream, structured / code / prose (tok/s) | 384.5 / 296.3 / 196.0 (383.2 / 297.0 / 196.1) | 385.0 / 296.1 / 204.3 (384.1 / 296.4 / 204.0) | 364.4 / 279.6 / 179.2 |
| One stream, first token (ms) | 12 / 15 / 15 (12 / 15 / 14) | 12 / 15 / 15 (12 / 15 / 15) | 128 / 108 / 111 |
| Four streams, all (tok/s) | 380.5 / 275.8 / 194.9 (379.5 / 275.1 / 194.5) | 381.1 / 275.7 / 203.1 (380.3 / 275.5 / 202.7) | 671.9 / 300.8 / 357.5 |
| Four streams, median first token (ms) | 1,588 / 275 / 3,093 (1,592 / 276 / 3,101) | 1,585 / 275 / 2,968 (1,588 / 276 / 2,975) | 215 / 225 / 217 |
| Eight streams, all (tok/s) | 380.1 / 276.2 / 194.9 (379.4 / 276.9 / 194.7) | 380.4 / 275.5 / 203.0 (379.7 / 275.6 / 202.6) | 678.3 / 347.8 / 336.3 |
| Eight streams, median first token (ms) | 3,693 / 621 / 7,196 (3,700 / 619 / 7,201) | 3,686 / 622 / 6,909 (3,695 / 621 / 6,924) | 1,339 / 462 / 2,456 |
| One stream, accepted drafts a step (of 5) | 4.96 / 3.70 / 2.12 (4.96 / 3.70 / 2.12) | 4.96 / 3.70 / 2.24 (4.96 / 3.70 / 2.24) | 4.97 / 3.80 / 2.02 |
| 50K cold prefill (tok/s) | 2,863 (3,359) | 2,870 (3,360) | 4,276 |
| A generator alone (tok/s) | 131.4 (130.9) | 130.9 (130.7) | 122.3 |
| A generator during a 50K read (tok/s) | - (one session: the reader waits) | - (one session: the reader waits) | 14.8 (reader 30.2 s) |
| 1M fill: first token (s) | 367.5 (151.3 at 522,240 tokens) | 366.6 (151.2 at 522,240 tokens) | 696.9 |
| Decode after the fill (tok/s); tokens a round | 114.2; 2.133 (120.4; 2.116 at 522,240 tokens) | 105.5; 1.969 (131.4; 2.286 at 522,240 tokens) | 50.1 |
| Identity: T=0 / seeded T=1, four prompts | 4 of 4 / 4 of 4 equal | 4 of 4 / 4 of 4 equal | |

Each cell is structured / code / prose where it holds three values. Against v0.0.12-beta the one-, four- and
eight-stream rows are equal within 0.5 %. The 1M fill now serves (first token 367.5 s on the published model, then
114.2 tok/s), where v0.0.12-beta's own fit held 522,240 tokens of prompt. The 50K cold prefill is slower, 2,863
against 3,359 tok/s on the published model (2,870 against 3,360 on v3): the 1M fit leaves room for 512 wide rows, where
v0.0.12-beta's 512K fit used 1,024; keeping 1,024 rows at 1M is a v0.0.15 item.

The published model against v3: the same bits a weight and layout (both map files 10,518,176 bytes, their
descriptors differing only in source, quantization config and digests); structured and code at every stream count, the
50K prefill, the 1M fill's first token and a lone generator within 0.4 %. Its prose runs 4.1 % slower at one stream
(196.0 against 204.3 tok/s, drafts accepted 2.12 against 2.24 a step), as on v0.0.12-beta (196.1 against 204.0): the
two maps write different texts, so their drafts differ. Decode after the 1M fill: 114.2 against 105.5 tok/s (one run
each).

On the same weights (Anemone's v3 column against vLLM), Anemone leads at one stream (385.0 / 296.1 / 204.3 against
364.4 / 279.6 / 179.2 tok/s; first tokens 12-15 ms against 108-128), on the 1M fill's first token (366.6 against 696.9
s) and on decode after it (105.5 against 50.1 tok/s). vLLM leads at four streams (671.9 / 300.8 / 357.5 against 381.1
/ 275.7 / 203.1 tok/s in all) and at eight (678.3 / 347.8 / 336.3 against 380.4 / 275.5 / 203.0), because Anemone
holds one 1M session and the other streams queue while vLLM's paged pool shares its tokens among four sequences; and
on the 50K cold prefill (4,276 against 2,870 tok/s), because the 1M fit leaves 512 wide rows. A one-session column has
no generator-during-a-read figure: its reader waits for the generator to finish.

**`--fitq_decode_integer_sums=5` against 0** on TP4_FITQ's v3 map (the elastic pool's 4-slot set, BATCH at
`--wide_rows=2048`, both in one lease; MIA end to end, tok/s in all):

| Category | One stream | Four streams | Eight streams | Accepted drafts a step, one / four streams |
| --- | --- | --- | --- | --- |
| code | 310.5 (303.2) | 566.4 (545.4) | 573.5 (547.3) | 3.700 / 3.700 (3.700 / 3.700) |
| structured | 382.6 (387.0) | 751.8 (744.1) | 751.7 (744.1) | 4.955 / 4.955 (4.955 / 4.955) |
| prose | 178.4 (199.7) | 398.8 (430.2) | 398.8 (428.9) | 1.509 / 1.494 (1.891 / 1.912) |

Quality of value 5 against 0: on the dev set above on TP4_FITQ's v3 map at 6 rows (1,385 cases, 707,735 positions, a
32,768-token context), paired deltas with 95 % intervals, KL -0.000099 [-0.000387, +0.000213], top-1 +0.001 points
[-0.038, +0.038], NLL -0.001600 [-0.002138, -0.001041]; on the golden corpus's 381 held-out cases on the published
model, KL 0.028105 (0.027879), NLL 0.101011 (0.100696) and top-1 97.058 % (97.041 %): KL +0.000226 ± 0.000249, NLL
+0.000315 ± 0.000421 and top-1 +0.017 ± 0.042 points, all at noise.

A decode call (operands to combine) of value 5's down against value 3's row table before its staged down stores, call
medians over two CMP 170HX cards a width at 150 W (card test build, 13 Dec 2026), in µs: 4 rows -1.04 at K2.5 and
-1.94 at K3; 8 rows -0.78 and -1.29; 16 rows -4.71 and -4.48; 24 rows -6.49 and -7.99; 48 rows -11.53 and -13.62; 64
rows -12.85 and -14.50. Energy was lower in 11 of 12 cells. Value 5's form under 4 rows is timed on the board below.

The FITQ decode call against TensorFold at
[aef8bcb6b](https://github.com/ashhart/TensorFold/tree/aef8bcb6b414225d9859a079ccb47596ec7c3677) (its head 0f14daaf1
has the same FITQ kernel files), absolute µs a call on a CMP 170HX at 150 W (card 0, 14 Dec 2026; each run's FITQ card
test gave its 90 identity lines the same), v0.0.12-beta in brackets; TensorFold's step is its whole MoE step. The
whole board is in [FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md#decode-kernels):

| Width | Rows | Call, default | Call, value 5 | TensorFold step | Gate/up, default | TensorFold gate/up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K2.5 | 1 | 36.4 (38.6) | 36.3 | 39.2 | 13.1 (13.1) | 21.7 |
| K2.5 | 4 | 97.4 (99.7) | 89.4 | 85.6 | 53.7 (53.8) | 48.7 |
| K2.5 | 16 | 325.1 (328.4) | 297.4 | 302.3 | 206.9 (207.2) | 192.9 |
| K2.5 | 64 | 906.2 (910.4) | 877.9 | 842.3 | 576.2 (573.7) | 537.9 |
| K3 | 1 | 38.5 (40.8) | 38.2 | 36.7 | 13.1 (13.1) | 17.9 |
| K3 | 4 | 104.3 (107.0) | 93.4 | 98.9 | 59.2 (59.6) | 59.3 |
| K3 | 16 | 358.2 (360.0) | 334.8 | 333.6 | 224.0 (225.7) | 214.9 |
| K3 | 64 | 1,076.5 (1,086.8) | 1,037.5 | 991.7 | 689.0 (690.7) | 644.8 |

On the 240 cells (five columns, four widths with t2p5dt3, twelve row counts) the default path leads 61, ties 6 and
trails 173 (v0.0.12-beta: 50, 13, 177); value 5 leads 106, ties 19 and trails 115. The call leads TensorFold's step at
one row at K2.5 and t2p5dt3 on the default path, at 9 cells at value 5.

**The elastic session pool** against static on each TP split at 1M with `--session_slots=max` (build 3f8b7ac0, before
the release's give-back fix, which changes when granules return to the pool, not the kernels, addresses or bits; not
measured again; each split's two arms in one lease, except TP4_FITQ's v3 map, whose static row is the table's above).
T=0 and seeded T=1 texts of the four identity prompts, one stream and four, equal static's on every split:

| Split | Slots, static / elastic | A 1,046,528-token prompt on elastic | Four streams, all, structured / code / prose (tok/s): elastic (static) |
| --- | --- | --- | --- |
| TP4_FITQ, v3 map | 1 / 4 (BATCH at `--wide_rows=2048`) | 503 after about 2 s (pool 607 MiB on cards 1 and 3) | 744.1 / 545.4 / 430.2 (381.1 / 275.7 / 203.1) |
| TP4_A4NX, 2.2 bpw map | 5 / 62 | admitted | 376.3 / 248.8 / 159.7 (757.4 / 511.7 / 422.8) |
| TP4_EXL3, 2.68 bpw map | 2 / 25 | 503 in 0.213 s (pool 1,967 MiB on cards 1 and 3) | 310.7 / 215.5 / 138.2 (438.9 / 290.6 / 239.7) |
| TP4_PRO | 1 / 1 (its served bound) | 503 in 0.224 s (pool 3,087 MiB on card 0) | 280.9 / 200.7 / 146.5 (280.8 / 201.0 / 146.4) |

On TP4_FITQ's 4-slot set the pool on cards 1 and 3 held two 50K prompts beside a 4,000-token generator, about 100K live
tokens in all, where static holds one session of the whole 1M; its 50K cold prefill ran at 3,275 tok/s (2,048 wide rows)
and a generator 123.9 tok/s alone and 7.1 during a 50K read beside it (reader 16.1 s). TP4_A4NX keeps thin steps past 8
slots, hence half the four-stream rate. Reclaim on TP4_FITQ (R&D builds of the elastic pool, 14 Dec 2026; 64K x 2, the
pool capped at one session): with a session directory on /dev/shm or on disk, every taken-back session came back with
the same texts at T=0 and at seeded T=1, 8 of 8 a tier; dropped, its next turn gave the same T=0 text (4 of 4) and 2 of
4 seeded T=1 texts differ (FITQ's prefill bits follow the chunk rows, Limits).

**Golden identity:** the defaults keep v0.0.12-beta's bits: golden release54 at 6 rows, 54 of 54 on each of six splits
(TP4_FITQ at v0.0.12-beta's 512K fit with `--wide_rows=1024`). Each case's logits SHA-256 on the release executable
(54a8abaf) equals v0.0.12-beta's (1cdf50c6): PP5, TP4_PRO, TP4_EXL3 on the 2.68 bpw map, TP4_A4NX on the
2.2 bpw map and PP5_A4NX on the `29-39` map with their default commands at 1M, and TP4_FITQ on the v3 map at
524,288 tokens with `--wide_rows=1024` on both executables.

### Fixes
- **Concurrent prompts under a decode cap ran one after the other.** With `--prefill_decode_rows` and no prompt head
  (`--prefill_order=0`), the chunk turn after a decode round followed the decode round's cursor, so one prompt took
  every chunk while a prompt admitted with it waited for its whole prefill: PP5's production argv with
  `--prefill_decode_rows=256 --prefill_decode_rounds=1` ended two concurrent 50K prompts 21.7 and 41.1 s after they
  were sent (23.7 and 23.8 s without the cap). The chunks now keep their own round, with `--prefill_prompt_chunks` 1
  or 0: each prompt's chunks are its own rows at the same cap, the same bits.
- **A start could plan against memory another process held at that moment** and serve fewer sessions without saying
  why (TP4_FITQ at 128K printed 3 sessions where the same command printed 5 a minute later). The fit line now names
  each card's free memory, and the arenas check their room again (Changes).
- **The knob catalogue's same-bits claims on TP4_FITQ.** `--tp_split_overlap`, `--tp_split_least_rows`,
  `--tp_wide_exchange`, `--chunks_in_flight`, `--prefill_chunk_rows` and `--wide_rows` were documented as the same
  bits on every split; on TP4_FITQ each moves the prefill's bits (a 50K prompt's T=0 text differs: FITQ's prefill
  bits follow the chunk's rows and halves). The catalogue now names the split each claim was measured on (TP4_EXL3)
  and TP4_FITQ's measured difference.
- **The static analysis' findings of this cycle:** the group combine's shared bytes are multiplied in `size_t`
  (`exl3_tc.c`, a small value, no change in behaviour); the elastic fields of the TP model description and the
  server's held-request fields fill their structs' alignment holes (layout only).
- **Test-only:** the slot-width test reads the down combine's lane-group mask as a warp-lane shift.

### Upgrade from v0.0.12-beta
Replace the executable. The model data, every map and descriptor and the storage profiles of v0.0.12-beta are unchanged,
and its documented commands parse (the server-profile parser check, 8 of 8 on the release executable). The new defaults:
- `--fitq_shared_operand_rows=2` and `--tp_parallel_launch=2` on TP4_FITQ, and `--exl3_tc_group_combine=1` on every
  decode TC MoE combine (TP4_EXL3, TP4_A4NX, TP4_FITQ, PP5_A4NX): the same bits (golden identity above).
- TP4_FITQ's fit ladder: a serve v0.0.12-beta refused for want of memory now runs at the first rung that fits, which
  its startup line names. Prompts within one chunk give the same outputs at every rung; a longer prompt's outputs
  follow the rung's rows. A command that gives `--wide_rows` keeps v0.0.12-beta's refusal.
- TP4_A4NX's 2.2 bpw map at 1M: 5 sessions on BATCH with its fallback knobs, where v0.0.12-beta served 4 on its BATCH
  set (Measured; the 1M fill's T=0 text follows the knob set).
- TP4_FITQ `--exactness=fast` with `--category=code`: `--fitq_decode_integer_sums=5`, lossy at noise; v0.0.12-beta's
  fast code tuples ran value 0's sums. `--fitq_decode_integer_sums=0` keeps them.
- `--session_pool`, `--session_pool_ahead`, `--session_pool_tokens`, `--tp_router_gather_rows`,
  `--fitq_decode_integer_sums`, `--fitq_decode_half_activation`, `--fitq_decode_down_stash` and
  `--exl3_tc_group_combine` are new; `--fitq_shared_operand_rows` takes 2 and `--tp_parallel_launch` takes 2.
- `GET /v1/anemone/stats` adds the six `pool_*` counters to its global part.

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental.
- **TP4_FITQ is R&D, opt-in and lossy**, with no exact recipe (exactness=exact is held). At 1M it serves one session
  at 512 wide rows, and its 50K cold prefill trails v0.0.12-beta's 512K fit and vLLM on the same weights (Measured).
  vLLM leads at four and eight streams.
- **The published FITQ model does not beat v3 on every set:** on the engine's dev set v3 leads on KL and top-1 (the
  published model on NLL); on the fresh92 half and the golden corpus the published model has the lower KL
  ([FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md#measured-quality)).
- **Prefill chunk width.** T=0 text is reproducible at a fixed `--wide_rows` and the same request history. `--wide_rows`
  sets the prefill chunk width, so another value can move chunk boundaries and change the order of the FFN sums, which
  can move logits. Compare runs at the same `--wide_rows`. Making these bits independent of the chunk width is a v0.0.15
  item.
- **The elastic session pool is a knob, static the default.** Elastic admission reserves the prompt
plus `max_tokens`. A request without `max_tokens`/`max_completion_tokens` reserves the rest of the 1M context, so on
TP4_FITQ, TP4_EXL3 and TP4_PRO it gets 503, and on TP4_A4NX such requests run only as many at once as the pool holds at
1M. Clients should send `max_tokens`, or start elastic with an explicit `--generated_tokens`. At 1M with
`--session_slots=max` the pool refuses a 1M prompt with 503 on TP4_FITQ (its 4 slots share about 100K live tokens on
cards 1 and 3), TP4_EXL3 and TP4_PRO; TP4_A4NX admits it but runs four streams at about half static's rate. Without
`--session_directory` a reclaimed session is dropped and its next turn prefills again: on TP4_FITQ the same text at T=0
but not the same bits at seeded T=1 (a `--session_directory` keeps them). The 503 message asks for fewer `max_tokens`
even when the prompt alone exceeds the pool. `pool_spill_loads` reads 0 on the RAM and disk spill tiers: those loads are
counted under `snapshots_loaded`. A load or clone backs a session in one run, so a later keep-trim may free nothing
physically; that is rare, and a v0.0.15 item. A command admitted on a slot whose earlier session held more keeps that
slot's granules past its kept tokens until its first step (or its end); any other command that grows first (the command
whose admission took that slot back, a session load or fork, or another session's prefill or decode steps) can grow into
that room and fail its allocation: a prompt's or decoder's step then stops the serve, while a session load or fork fails
alone (a spilled session's snapshot is then deleted and its next turn prefills again; a fork's request starts cold). The
fix (a waiting command is trimmed wherever the pool gives granules back) is a v0.0.15 item.
- **Decode beside a concurrent long prefill:** a decode stream next to a concurrent long prefill drops to 7-9 tok/s on
  every multi-session split, as in v0.0.12-beta; decode fairness is a v0.0.15 item.
- **`--fitq_decode_integer_sums=5` slows prose** by 7.0 to 10.7 % through draft acceptance, so it applies with
  category=code alone.
- **TP4_A4NX's 2.2 bpw map at 1M** serves its 5 sessions on BATCH's fallback knobs: one prose stream 186.6 tok/s
  (203.8), four prose streams 424.4 in all (481.1), the 50K prefill 3,477 tok/s (3,747), the 1M fill's first token
  303.3 s (281.9) (Measured).
- **TP4_EXL3's 2.9 bpw map was not measured for this release**; its rows are the 2.68 bpw map's
  (`--exl3_unrated_map=1`, no quality claim).
- **PP5 at eight streams** of 6 sessions gives less in all than at four (680.9 against 800.7 tok/s structured), as on
  v0.0.12-beta: two streams wait for a session.
- Carried from v0.0.12-beta: PP5_A4NX and TP4_A4NX's hybrid maps are lossy and opt-in; the EXL3 tile quantizer and
  the A4NX tile search are libraries with their tests; TP4_A4NX's 2.2 bpw map is lossy (93.89 % top-1 on the 435-case
  corpus) and has no exact recipe; PP5's fast tier is lossy; auto-batching runs the command again once;
  `--prefill_order=4` applies only with the TP4_EXL3 and TP4_A4NX BATCH recipe; the 2.68 bpw EXL3 map serves only on
  `--exl3_unrated_map=1`; TP4_PRO serves at most 6 sessions and 1.5M session tokens; `prompt_cache_retention` and
  Messages `metadata` are refused; 18 static-analysis findings known since v0.0.8-alpha remain in the quality-check
  programs under `tests/check_cases/quality/`.

### Known debts (for v0.0.15)
- **FITQ encoding:** the full one-encode re-map of every layer on the six-domain corpus, one-sided, ending with its own
  end-to-end row-scale refit (six layers re-encoded alone lowered their layer error but raised the whole model's KL on
  the fresh92 half without that refit).
- **The elastic re-fit**: give a waiting command's slot its granules back before another command grows (Limits); keep
  one full-context range backable on every card beside the first steps, counting the BATCH workspace the slot count
  brings, then measure the pool as a default again.
- **Decode fairness** beside a concurrent long prefill on every multi-session split.
- **TP4_FITQ's prefill at 1M:** find the workspace for 1,024 or more wide rows at 1M (the context stays 1M).
- **The gate/up main loop's census:** at K2.5 4.92 M instructions outside the loop against TensorFold's 3.64 M (the
  item-state stores, the post-loop move and reload, the load prologue and the epilogue).
- **Prefill bits independent of the chunk width** (`--wide_rows`) and of the request history (a prefix-cache hit
  shifts the chunk plan).
- Value 5's prose draft acceptance; the 503 message's wording; the `pool_spill_loads` counter;
  `pool_sessions_reclaimed` also counts empty slots it takes back.
- Carried from v0.0.12-beta: balancing TP4_FITQ's expert blocks over the ranks; `anemone generate`'s exit status after
  a device error; TP4_PRO's fault when card 0 keeps under about 1 GiB after the arenas; BATCH's limit of 8 sessions; the
  auto-batching's forked fit and second start; a BATCH-only knob refused without `--concurrency=multiple`; the fixed
  draft block; PP5's fast tier's unmeasured rows; the PR layout's own golden capture; a stale
  `ANEMONE_CONCURRENCY_AUTO`; and the items carried before.

### Release check
The release executable (SHA-256 `54a8abafa4270465988b480b4382068726bc5806d75b7ecf5a2600e1fdcc19cf`, source
`519227b876b268abc206d9ac9838c420af19131d`, which prints `Anemone v0.0.13-beta`) was built on the reference machine on
14 December 2026 (`make -j64 release` in a clean export of that source). The commits after that source change only
documentation.
- **CPU:** every part of `make check` at the release source passed in one attempt (`env -i`, no visible GPU): host
  tests 198 of 198 in the release, debug, thread and profile builds and 128 in the model-less build; the header check,
  318 headers in each of three builds; cppcheck and clang-tidy 0 findings; the lints and the python tests.
- **Golden identity:** the release executable against v0.0.12-beta's, 54 of 54 golden cases on each of six splits
  (Measured).
- **Card-to-card bits of value 5:** the card test build of source `9b862940` (the `.cu` and `.cuh` files under `source/`
  differ from the release source's in comments only): the default path and value 5 at K2.5 and K3
  gave 36 of 36 (width, rows, arm) digests equal on all four CMPs, with no repeat failure; four 1..64..1 row sweeps of
  value 5 were batch-invariant, their row 0 equal across cards.
- **Repro and server profiles:** the release executable is a clean-export build (`git archive`) of the release source;
  its parent source (`1ade694c`, without the two `MUST_CHECK` attributes and the test file's named constants) built the
  same file. The server-profile parser check passed 8 of 8 on the release executable.
- **Card tests:** not run again at the release source; its kernel code is the card test build's above, and the release
  source's changes after it are host code (the elastic pool's give-back), covered by the host tests.

## v0.0.12-beta

Anemone v0.0.12-beta accepts the image requests real clients send: every image form of Chat Completions, Responses
and Anthropic Messages, images by content (progressive JPEG, WebP, GIF and BMP besides PNG and baseline JPEG), HTTP(S)
image URLs downloaded by the server (new; `--image_download=0` refuses them as v0.0.11-beta did), up to 256 images a
request at no extra VRAM or session cost, `cache_control` anywhere, and chunked request bodies, with each refusal
named. It also brings initial FITQ support: TP4_FITQ (`--placement=tp4_fitq`, R&D, opt-in, lossy) serves the
public FITQ 3.0 bpw checkpoints on the four CMPs, ahead of vLLM on the same weights at one stream, with faster FITQ
decode kernels by default (the same bits). The FITQ encoder's best map and the kernel board against TensorFold are
recorded as they stand, with the work left for v0.0.13. On every configuration v0.0.11-beta served, each new default
gives the same bits; requests v0.0.11-beta refused may now be served.

### Changes
- **Image inputs from real clients.** v0.0.11-beta answered 400 to image requests that common clients send as a
  matter of course: an `image_url` object with hints beside the URL, an Anthropic `url` source, a `cache_control` on a
  block, a progressive JPEG (most phone and web screenshots), a ninth image in a long history, or a chunked body.
  Each such answer refused a valid request. Now:
  - **Request forms.** Chat takes `{"type":"image_url","image_url":{"url":…}}` with `detail`, `format`,
    `cache_control` or any other hint beside the URL (ignored), or the URL string directly in `image_url`; Responses
    takes `input_image`, also inside a `function_call_output`; Messages takes image blocks with `base64` or `url`
    sources in user content and in tool results, `media_type` optional. A typed base64 source may hold a whole data
    URL, and data URLs take mixed case, `image/jpg` or any other type, parameters before `;base64`, whitespace,
    missing padding and the URL-safe alphabet. Image order is kept across tool turns.
  - **Formats by content.** The bytes decide the format, never the declared type. PNG: every color type and depth,
    interlaced, an APNG's default image; bytes after IEND, a missing IEND, ancillary chunks with bad CRCs and palette
    indices past the palette are accepted as libpng accepts them. JPEG with 8-bit samples: baseline, extended and
    progressive frames, every subsampling (libjpeg's fancy upsampling for 2x1, 2x2 and 1x2, replication for other
    whole ratios), restart markers after any padding, bytes after EOI or a missing EOI, CMYK read as Pillow reads it;
    with a 64-bit bit reader and table Huffman decode, a 3840x2160 baseline JPEG decodes in 319 ms on one core of the
    reference machine (v0.0.11-beta 570 ms). WebP lossy and lossless (an animation's first frame), with bytes after
    RIFF and any pad byte; GIF (the first frame); uncompressed 24- and 32-bit BMP. No EXIF rotation, as the model's
    reference processor.
  - **Named refusals and limits.** Arithmetic-coded, lossless, hierarchical and 12-bit JPEG, TIFF, HEIF/HEIC, AVIF,
    JPEG 2000, JPEG XL, ICO, PDF and SVG answer `unsupported_image_format` with their name; a `file_id` or `file`
    source is refused by name (the engine holds no files). The limits, each a 400 with its own code: 256 images a
    request (`image_count_limit`), 16 MiB an encoded image (`image_bytes_limit`), 32,768 pixels a side and 33,554,432
    pixels an image (`image_pixels_limit`, before any decode work), 384 MiB of decompressed rows an image, 256 scans a
    JPEG (`image_scans_limit`, before any decode work; libjpeg's progressive scripts use 10), and 2 GiB of a request's
    original bytes and prepared patches in host memory (`image_memory_limit`). The body takes up to 67,092,480 bytes
    (64 MiB less the head; 413 above).
  - **HTTP(S) image URLs are downloaded (new).** v0.0.11-beta refused every `http://` and `https://` image URL
    (`remote_image_url`); the server now downloads them through the host's `/usr/bin/curl`, resolving names with
    `/usr/bin/getent`, so it makes outbound requests for its clients. New knobs: `--image_download=0` refuses image URLs
    by name as v0.0.11-beta did (default 1), and `--image_allow_private=1` admits local and private destinations
    (default 0: refused, with the IETF protocol block 2001::/23, 6to4 and the documentation ranges 2001:db8::/32 and
    3fff::/20). Each destination is pinned and checked again at every redirect (three at most, eight seconds a
    request); proxies and client credentials are disabled. Inline images need neither program.
  - **Decoding off the poller.** Four worker threads download, decode and prepare images; no image is decoded on the
    server's polling thread. Up to 16 image requests are held, four running and the rest waiting in arrival order;
    the next is 503 with `Retry-After`.
- **Up to 256 images a request at no extra VRAM or session cost** (was 8). A session's 8,192 embedding rows on card 0
  become a ring: images are encoded in prompt order just before the prefill steps that read them, the rows of images
  already read are reused, and images in a reused prompt prefix are not encoded again. The session's 256-byte device
  record holds 30 resident spans of 8 bytes. Up to eight images fill the ring from row 0 as before, so their answers
  are unchanged; a long coding history with dozens of screenshots serves in one request. Host memory: each image
  holds up to about 10.8 MB of patches (9,216 x 588 BF16 values) besides its encoded bytes until its request's
  prefill ends, at most 2 GiB a request (`image_memory_limit`).
- **`cache_control` is accepted and ignored** on a Chat request, a message, a content part and a tool, and anywhere in
  a Messages body: the server manages cache lifetime itself. `prompt_cache_retention` is still refused.
- **Chunked request bodies.** A POST may carry HTTP/1.1 `Transfer-Encoding: chunked` instead of a `Content-Length`;
  chunk extensions and trailers are read and ignored, the decoded bytes count toward the same 67,092,480-byte cap,
  and the body is decoded in place. Other transfer codings stay 501; chunked together with `Content-Length` is 400.
- **TP4_FITQ: initial support** (`--placement=tp4_fitq`, R&D, opt-in, lossy, never a default). TP4_FITQ serves FITQ 1.0
  maps on the four CMPs with TP4_A4NX's settings, among them the hybrid of
  [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v3 (original MXFP4 routed experts on
  layers 9, 24-26, 28 and 29; t3 from
  [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw)
  on 14 layers; t2p5dt3 from
  [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB)
  on 20), built with `make_virtual_pack.py --original-layers`. On the same weights and the same four CMPs it decodes
  faster than vLLM at one stream and answers first in a fraction of the time (Measured). Its fit on that map: one
  session of 524,288 tokens with `--wide_rows=1024`, or two of 262,144; **not yet 1M** (the in-tree t3 map, which is
  smaller, fits one session of 1M). Ranks 1 and 3 hold 10,972 MiB more expert blocks than rank 2 (the intermediate
  split 5/4/5/4), and rank 0 holds the embedding, head and draft; balancing them is the v0.0.13 fit work. Two decode
  changes, both the default and both the same bits:
  - `--fitq_decode_lean_items` (default 1): the pointer passes' lane-stream products as lean items, a hi lane and its
    lo partner each finishing half the outputs they share from one 32-bit exchange a sum; a one-row job skips the
    turns its rows never reach, shared rows take their column sums from the operands kernel, and short slices run up
    to four to an item. CMP 170HX, gate/up at K2.5: 15.2 to 13.1 us at one row, 111.7 to 104.5 at eight, 156.9 to
    149.6 at twelve; K3 at twelve rows 178.3 to 169.6 (card tests, R&D builds). `=0` keeps the pointer passes' own
    epilogue.
  - `--fitq_decode_activate_ahead` (default 1): a decode call of at most 74 pairs (12 rows) runs its activations
    with each warp looking up its own pair and every slice's partials loaded at once: K2.5 activation 15.84 us against
    18.69 at 12 rows; the whole decode call at 12 rows 210.1 / 239.6 / 271.0 us at K2 / K2.5 / K3 against 211.0 /
    239.1 / 271.8. `=0` keeps the base activations.
- **Mixed-width FITQ layers on TP4_FITQ.** A layer's routed experts may hold two (gate and up, down) width pairs:
  expert 0's and a second pair with a mask of the experts that hold it (`exl3_second_bits`, `exl3_second_down_bits`,
  `exl3_second_experts`). TP4_FITQ's tensor-core MoE serves such a layer as two expert groups, each call at its own
  widths: in decode the job table is split by group and both calls share one combine, which sums every route of a row
  in slot order and rounds once, as an ungrouped call does (a split of one width pair into two groups gives the
  ungrouped call's bits); in prefill the second group's row sums are added into the first's. The groups' job tables,
  picks and row sums are planned only for a map with a mixed layer, so single-width maps keep their arenas, programs
  and kernels unchanged. Every other split and recipe refuses a mixed layer before anything loads (the PP plan, TP
  without the TC MoE, the exact recipe, rotation, a codebook other than FITQ, widths the TC entries lack), and a layer
  with a third pair or an expert whose up width differs from its gate's is refused. This is the path that serves the
  encoder's allocated maps.
- **FITQ width allocation and calibration tools (experimental, offline).** `fitq_allocate.py` picks, for each expert of
  a layer, between a t2p5 gate/up record and one alternative (t2 or t3) at the selection's original aggregate gate/up
  trellis size (bytes may move between layers), from per-expert route counts, Hessian-weighted errors and optional
  two-point sensitivity probes; `fitq_sidecar.py --selection` writes the chosen records and checks the width and byte
  constraints again ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)). `fitq_calibration.py` selects
  complete off and low effort pairs within each calibration domain and binds assistant logit masks to the rendered
  conversations for separate sensitivity runs. Neither changes a serving axis.
- **FITQ encoder tools.** `fitq_ldlq.py --finished-rows MANIFEST` resumes a run after the captured rows of finished
  layers were deleted to free disk: each listed dump must be gone and its layer finished in the file (every planned
  record re-read at its SHA-256), every other dump must match the pinned manifest. The search, the Hessians and the
  records' bits are unchanged. Builds with `-DDIAG_FULL_STEP_ROWS` (never a release build) record every prompt row
  through every layer with its six routes behind the decode tensor-core MoE too, for calibration captures longer than
  the prefill cone. Design credit for the FITQ tools: Morrowmake FITQ and TensorFold, Apache-2.0, design only; no
  upstream source included. Where the encoder stands against the public checkpoints:
  [FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md).

### Measured
On the reference machine on 12 December 2026 (UTC), the CMPs at 150 W: the release executable (SHA-256 prefix 1cdf50c6)
and, in brackets, v0.0.11-beta's release executable (162a65ea), each in its own lease, through one client with the same
prompts and settings (T=0, thinking off; MIA's structured, code and prose answers (400, 48 and 400 tokens) at one, four
and eight streams, five runs at one stream and three at four and eight; a 50K-token cold prefill, the median of three; a
generator decoding while another session reads 50K tokens; decode of 256 tokens after a filled context). The
filled-context rows are single runs on prompts with a fresh nonce, whose texts and draft acceptance differ between runs:
they vary by up to about 20 %. Every MIA text is identical between the two executables: 33 of 33 on PP5 and 33 of 33 on
each TP4_FITQ serve.

Original PP5 with production's argv (6 sessions of 1M, DSpark 5, cards 0, 1, 3 and 4 the CMPs and card 2 the PRO):

| Original PP5, 6 sessions of 1M | v0.0.12-beta (v0.0.11-beta) |
| --- | ---: |
| One stream, structured (tok/s) | 247.9 (248.4) |
| Four streams, structured per stream / all (tok/s) | 204.6 / 798.9 (205.3 / 801.6) |
| Four streams, structured median first token (ms) | 41 (41) |
| Eight streams, structured per stream / all (tok/s) | 135.0 / 679.5 (135.6 / 682.1) |
| Eight streams, structured median first token (ms) | 40 (39) |
| One stream, structured first token (ms) | 15 (15) |
| One stream, code (tok/s) | 190.6 (191.0) |
| Four streams, code per stream / all (tok/s) | 143.8 / 499.9 (144.0 / 500.6) |
| Four streams, code median first token (ms) | 43 (43) |
| Eight streams, code per stream / all (tok/s) | 90.2 / 417.9 (99.4 / 453.0) |
| Eight streams, code median first token (ms) | 101 (58) |
| One stream, code first token (ms) | 19 (19) |
| One stream, prose (tok/s) | 129.6 (129.7) |
| Four streams, prose per stream / all (tok/s) | 106.8 / 422.5 (107.3 / 424.5) |
| Four streams, prose median first token (ms) | 43 (43) |
| Eight streams, prose per stream / all (tok/s) | 71.1 / 362.9 (71.5 / 364.4) |
| Eight streams, prose median first token (ms) | 60 (58) |
| One stream, prose first token (ms) | 19 (19) |
| One stream, accepted drafts a step (of 5), structured / code / prose | 4.96 / 3.70 / 2.04 (4.96 / 3.70 / 2.04, from a later v0.0.11-beta lease) |
| 50K cold prefill (tok/s) | 4,315 (4,326) |
| A generator alone / during a 50K read (tok/s); the reader | 93.3 / 9.2; 3,339 tok/s (15.0 s) (93.3 / 9.2; 3,346 tok/s (15.0 s)) |
| Decode after 129,024 tokens filled (tok/s; first token s; prompt tokens) | 88.6; 28.7; 129,052 (84.3; 28.6; 129,052) |
| Decode after 522,240 tokens filled (tok/s; first token s; prompt tokens) | 93.6; 125.3; 522,267 (92.0; 125.3; 522,270) |
| Decode after 1,046,528 tokens filled (tok/s; first token s; prompt tokens) | 85.4; 284.7; 1,046,559 (88.0; 284.9; 1,046,559) |

The eight-stream code runs last under a second each (48-token answers): the three runs gave 370.5, 452.4 and 417.9 tok/s
in all (v0.0.11-beta 370.0, 453.0 and 453.2).

TP4_FITQ (`--placement=tp4_fitq`) on the v3 hybrid map (SHA-256 prefix bfead3e9;
[SERVING.md](docs/models/deepseek_v41_flash/SERVING.md#53b-tp4_fitq-a-fitq-map-rd)), the four CMPs only: at 262,144 tokens
(the fit: 1 session on thin steps, 2 on BATCH, chosen at startup) and at 524,288 with `--wide_rows=1024` (1 session);
at 1M it is refused. The last column is vLLM on the same weights and the same four CMPs:
[mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v4 (e024db92: vLLM 0.35.0 with the CMP
kernels of kprinssu/vllm-170hx), TP4 at 1,048,576 tokens (TP must divide the 64 heads, so the PRO stays idle; vLLM's
paged pool holds 1,214,129 tokens shared by its 4 sequences), its serve flags with DSpark 5, the KV offload lowered
from its 32 GiB to 16 GiB (this host's /dev/shm; the cold nonce prompts never reach it), measured the same day with
the same client:

| TP4_FITQ, v3 map | 2 sessions of 256K | 1 session of 512K | vLLM, same weights, TP4 1M |
| --- | ---: | ---: | ---: |
| One stream, structured (tok/s) | 387.4 (379.4) | 384.6 (377.0) | 364.4 |
| Four streams, structured per stream / all (tok/s) | 256.7 / 504.8 (250.5 / 492.5) | 383.6 / 380.3 (376.1 / 372.8) | 184.4 / 671.9 |
| Four streams, structured median first token (ms) | 814 (834) | 1,588 (1,621) | 215 |
| Eight streams, structured per stream / all (tok/s) | 256.2 / 504.1 (249.7 / 491.2) | 382.8 / 379.6 (375.1 / 372.1) | 181.5 / 678.3 |
| Eight streams, structured median first token (ms) | 2,401 (2,464) | 3,697 (3,770) | 1,339 |
| One stream, structured first token (ms) | 14 (14) | 12 (12) | 128 |
| One stream, code (tok/s) | 306.2 (300.4) | 295.3 (290.5) | 279.6 |
| Four streams, code per stream / all (tok/s) | 206.7 / 370.5 (204.3 / 366.2) | 294.4 / 274.9 (289.1 / 270.2) | 128.4 / 300.8 |
| Four streams, code median first token (ms) | 153 (155) | 276 (281) | 225 |
| Eight streams, code per stream / all (tok/s) | 207.4 / 372.2 (205.2 / 368.1) | 293.8 / 275.0 (288.8 / 270.0) | 130.8 / 347.8 |
| Eight streams, code median first token (ms) | 408 (414) | 622 (635) | 462 |
| One stream, code first token (ms) | 15 (15) | 15 (15) | 108 |
| One stream, prose (tok/s) | 198.0 (194.7) | 203.8 (199.8) | 179.2 |
| Four streams, prose per stream / all (tok/s) | 152.1 / 299.3 (149.9 / 294.8) | 203.6 / 202.6 (199.8 / 198.8) | 94.8 / 357.5 |
| Four streams, prose median first token (ms) | 1,360 (1,379) | 2,975 (3,034) | 217 |
| Eight streams, prose per stream / all (tok/s) | 151.2 / 299.7 (148.8 / 295.0) | 203.4 / 202.4 (199.4 / 198.5) | 90.1 / 336.3 |
| Eight streams, prose median first token (ms) | 4,022 (4,086) | 6,928 (7,065) | 2,456 |
| One stream, prose first token (ms) | 15 (15) | 15 (15) | 111 |
| One stream, accepted drafts a step (of 5), structured / code / prose | 4.96 / 3.70 / 1.83 (4.96 / 3.70 / 1.83) | 4.96 / 3.70 / 2.24 (4.96 / 3.70 / 2.24) | 4.97 / 3.80 / 2.02 |
| 50K cold prefill (tok/s) | 3,264 (3,257) | 3,355 (3,353) | 4,276 |
| A generator alone / during a 50K read (tok/s); the reader | 123.1 / 7.2; 3,085 tok/s (16.2 s) (120.7 / 7.6; 3,078 tok/s (16.3 s)) | - (one session) | 122.3 / 14.8; 1,658 tok/s (30.2 s) |
| Decode after 129,024 tokens filled (tok/s; first token s; prompt tokens) | 128.5; 38.1; 129,050 (133.0; 38.1; 129,052) | 134.0; 37.1; 129,053 (135.9; 37.2; 129,055) | 114.3; 34.9; 129,054 |
| Decode after 522,240 tokens filled (tok/s; first token s; prompt tokens) | - | 127.0; 151.3; 522,270 (137.2; 151.5; 522,270) | 83.7; 228.3; 522,269 |

The 512K column holds one session, so its 50K reader waits for the generator and the mixed-load row does not apply
(for v0.0.11-beta either). Each decode step at the measured acceptance (one plus the accepted drafts, divided by
tok/s), structured / code / prose: TP4_FITQ at 256K 15.4 / 15.3 / 14.3 ms, vLLM 16.4 / 17.2 / 16.9, PP5 24.0 / 24.7 /
23.5. One-stream accepted drafts a step: TP4_FITQ 4.96 / 3.70 / 1.83 at 256K (prose 2.24 at 512K), vLLM 4.97 / 3.80 /
2.02. TP4_FITQ leads vLLM at one stream (rates and first tokens), on decode and the first token after 522K filled,
on decode after 129K filled, on the 50K reader during a generator's decode (3,085 against 1,658 tok/s), and on code
at four and eight streams (370.5 / 372.2 against 300.8 / 347.8 tok/s in all; first tokens 153 / 408 against 225 /
462 ms). vLLM leads on structured and prose output at four and eight streams (rates and first tokens: TP4_FITQ holds
one or two sessions and the other streams queue), on the 50K prefill (4,276 against 3,264 to 3,355 tok/s), on the
first token after 129K filled (34.9 against 37.1 to 38.1 s), on the generator during a 50K read (14.8 against 7.2
tok/s), and it serves 1M. TP4_FITQ's one-stream rates rose from v0.0.11-beta by the default lean items and
activations ahead (the same texts).

The FITQ decode kernels against TensorFold and the encoder's quality against the public FITQ maps:
[FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md).

### Fixes
- **A refused step inside a wide FFN phase was dropped.** In `ds41f_exl3_wide_ffn_phases`, the branches that sum a
  chunk's routed and shared rows over the owner rings or the copy-engine rings (the default `--tp_wide_exchange`) set
  their status directly instead of chaining it: a step that failed before them (the shared launches, the router's wide
  select, the quantization or the routed launches) was logged and then overwritten, and the program was prepared
  without its launches. Both branches now chain their call; a successful preparation emits the same launches as
  before. `ds41f_split_overlap_program_test` refuses a wide program whose router table is misaligned on both rings.
- **Test-only:** the full TC MoE card test's job fill checks its capacity before reading the next job (the debug
  build's undefined-behaviour sanitizer stopped it past the table), and the image window test counts its encodes from
  a restarted host work log (40 images' launches outgrow the log's 16,384 entries).

### Upgrade from v0.0.11-beta
Replace the executable. The model data, every map and descriptor and the storage profiles of v0.0.11-beta are
unchanged, and its documented commands parse. The new defaults:
- `--fitq_decode_lean_items=1` and `--fitq_decode_activate_ahead=1` on TP4_FITQ: the same bits.
- Image requests: everything v0.0.11-beta accepted gives the same answer (up to eight images fill the ring from row 0
  as before); requests it refused with 400 or 501 (the forms above, a ninth image, a chunked body, `cache_control`) are
  now served. A client that relied on a refusal for any of them now gets an answer. v0.0.11-beta prepared every
  image on its polling thread; v0.0.12-beta prepares them on four workers, and past 16 image requests in preparation
  at once the next is 503 with `Retry-After`.
- HTTP(S) image URLs: v0.0.11-beta refused them (`remote_image_url`); v0.0.12-beta downloads them by default, to
  public destinations only, so the server makes outbound HTTP(S) requests for its clients through `/usr/bin/curl` and
  `/usr/bin/getent`. `--image_download=0` keeps v0.0.11-beta's refusal; `--image_allow_private=1` admits local and
  private destinations. Both knobs are new.

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental.
- **TP4_FITQ is R&D, opt-in and lossy**, with no exact recipe. On the v3 hybrid map it fits one session of 512K (with
  `--wide_rows=1024`) or two of 256K, not 1M; its 50K prefill trails vLLM's on the same weights (Measured).
- **The FITQ encoder does not yet beat the public v3 map** at equal bytes on KL or top-1 (it does on NLL):
  [FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md).
- **The FITQ decode call trails TensorFold's MoE step** at every row count and width except one row at K2.5 and
  t2p5dt3, where it ties (one row at K2: 38.5 against 35.5 us; K3: 40.8 against 36.8):
  [FITQ_STATUS.md](docs/models/deepseek_v41_flash/results/FITQ_STATUS.md#decode-kernels).
- `prompt_cache_retention` and Messages `metadata` are still refused.
- Carried from v0.0.11-beta: PP5_A4NX and TP4_A4NX's hybrid maps are lossy and opt-in; the EXL3 tile quantizer and
  the A4NX tile search are libraries with their tests (no converter writes an EXL3 or A4NX map with them yet);
  TP4_A4NX's 2.2 bpw map is lossy (93.89 % top-1 on the 435-case corpus) and has no exact recipe; PP5's fast tier is
  lossy; auto-batching runs the command again once; `--prefill_order=4` applies only with the TP4_EXL3 and TP4_A4NX
  BATCH recipe; the 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; TP4_PRO serves at most 6 sessions and
  1.5M session tokens; 18 static-analysis findings known since v0.0.8-alpha remain in the quality-check programs under
  `tests/check_cases/quality/`.

### Known debts (for v0.0.13)
- TP4_FITQ at 1M: balance the expert blocks over the ranks and move rank 0's embedding, head or draft.
- The FITQ decode glue (operands, activation and combine) and the gate/up main loop against TensorFold, and the
  encoder's equal-byte map against v3 (the plans in FITQ_STATUS.md).
- Carried from v0.0.11-beta: `anemone generate`'s exit status after a device error; TP4_PRO's fault when card 0 keeps
  under about 1 GiB after the arenas; BATCH's limit of 8 sessions; the auto-batching's forked fit and second start; a
  BATCH-only knob refused without `--concurrency=multiple`; the fixed draft block; PP5's fast tier's unmeasured rows;
  the PR layout's own golden capture; a stale `ANEMONE_CONCURRENCY_AUTO`; and the items carried before.

### Release check
The release executable (SHA-256 `1cdf50c68c9b8968d7c9e523b40ecb47f4066f712a3757c463218a06fd8d485e`, source
`8b4d8a74aff8d86ab59c7e03980b33a5f31f5a52`, which prints `Anemone v0.0.12-beta`) was checked on the reference machine
before the tag, on 12 December 2026. The card shares in debug and profile and the compute-sanitizer pairs ran on the
candidate before the review's fixes (SHA-256 prefix bdb5b5aa, source `fa063653`). The changes since touch the server,
the image input, the option table and its generated knob catalogue (`--image_download`), their tests, the tools' knob
catalogue, the REUSE metadata, the documentation and the model-less build's warnings (`make no_models` leaves
`-Wnull-dereference` out; every other build's command lines are unchanged, and the release executable is the same file):
no kernel, model, runtime or loader source. Because the option table lies outside the server and image code, the card
tests' release share was run again after that change (source `1a1b14f6`; the release source after it changes only the
model-less build's flags, and a dry run of the release, debug, profile and thread builds, the encoders and the card
tests prints the same commands at both). Every other row ran on the release executable or its build tree.
- **CPU:** every part of `make check` at the release source with the release documentation passed: host tests 196 of
  196 in the release, debug, thread and profile builds; the header check, 318 headers in each of three builds; cppcheck
  and clang-tidy 0 findings; the python tests, the FITQ calibration and allocation tests among them. No tracked file
  changed. The image decoders under libFuzzer with the address and undefined-behavior sanitizers: four corpora (JPEG,
  PNG, WebP, other) of 1,000,000 runs each, no finding.
- **Repro:** a clean `make release` of a `git archive` export of the release source (`env -i`, an empty `HOME`, no
  visible GPU) gives the SHA-256 above: 127 CUDA modules, no warning.
- **Server profiles:** the release executable parses the release's SERVER_PROFILE_COMMANDS.json, 8 of 8: the five
  arrays without data paths and three with their maps (EXL3 balanced, TP4_A4NX balanced and the EXL3 guard).
- **Card tests:** the release build's share of `make card_tests` at source `1a1b14f6`, 77 of 77 programs exit 0. On the
  candidate before the review's fixes: the release share (77 of 77 programs exit 0), the profile share (77 of 77), the
  debug share with address and undefined-behavior checking (77 of 77), and compute-sanitizer's memory check on 26 card
  and program pairs (the image routing, index select, vision and vision merge tests on all five cards, the relaxed trunk
  on the four CMPs, the TC MoE expert groups on two), 26 of 26 with no error.
- **Live requests:** the release executable with production's launch arguments on its own port and a throwaway key, 78
  of 78 checks: the six text prompts and an image prompt equal to v0.0.11-beta's at T=0; the image matrix with
  `cache_control` on every message, part, tool and request (eleven images across the formats, six request forms, a
  Responses tool output, an image history plain, chunked and streamed, eight images), its 21 answers equal to an earlier
  build's without `cache_control`; nine, forty and a hundred images served, the health route answering within 0.104 s
  throughout the forty; 257 images, HEIF, 16 MiB, a `file_id` source, a loopback URL and the documentation ranges
  3fff::/20 and 2001:db8::/32 refused by name; bodies at and over the caps, chunked and malformed; two remote HTTPS
  images (WebP and JPEG) downloaded and answered; text, history and forty-image requests through a TLS reverse proxy;
  and Messages bodies with `--anthropic_messages=1`.
- **README columns:** the PP5 and TP4_FITQ columns under Measured ran on the release executable in one lease, with
  v0.0.11-beta's release executable in brackets (the same day, client and commands); the MIA texts are equal to
  v0.0.11-beta's, 33 of 33 on PP5 and 33 of 33 on each TP4_FITQ serve. PP5 ran with production's launch arguments (6
  sessions of 1M): one, four and eight streams, the 50K prefill and mixed load, and decode after 129K, 522K and a fresh
  1,046,559-token prompt.
- **Service start:** started as the reference machine's service starts it (its wrapper and launch arguments, the lease
  holding the cards): ready in 25 s, then health, models, a text, an image and four concurrent text requests at the
  server's sampling (T=1, top_p=1), each 200, and a clean stop. Fraser's bench (10 runs, T=0, thinking off, 2,048
  tokens, one stream, a fresh nonce each run) at 524,288 tokens: median 175.3 tok/s (5.70 ms a token), best 181.7, first
  token 1,345 ms, 38.5 steps a second; v0.0.11-beta's release executable in the same lease 179.7 tok/s (5.57 ms), best
  187.3, 1,349 ms, 38.3 steps a second. The medians differ by draft acceptance on the fresh prompts (4.56 against 4.72
  tokens a step).

## v0.0.11-beta

Anemone v0.0.11-beta adds an exact one-pass top-k sampler, with which sampling at top_k=20 decodes at the top_k=0 rate
on every GPU split; GPU split PP5_A4NX, PP5's pipeline over a hybrid A4NX map; hybrid A4NX maps on TP4_A4NX, the 3.0
bpw delta pack among them; and the in-tree encoders: FITQ 1.0 read and written from its specification, the FITQ encoder
and its card searches, exact card Hessians, the EXL3 tile quantizer and the A4NX tile search, each held to a CPU
reference by host and card tests, written from scratch with no dependency. The A4NX and FITQ decode products run at
running pointers by default, with the same bits. On every configuration v0.0.10-beta served, each new default gives
the same bits as the code it replaces or changes drafts only; PP5_A4NX and TP4_FITQ are lossy and opt-in.

### Changes
- **Exact top-k in one pass** (`--sampler_top_k_single`, default 1 on every split; `=0` restores the 64-pass bisection).
  top_k keeps a row's k largest sampler keys. The bisection found the k-th largest in 64 passes over the vocabulary, and
  on vocabulary shards (`--tp_head_shards=1`, TP4_EXL3's and TP4_A4NX's balanced rows) each pass added a four-rank
  exchange. The one pass takes the k-th largest of the threads' own largest keys as a lower bound, collects the keys at
  or above it, sorts them and takes rank k-1: the same cutoff key, so the same weights, tokens and logits. On shards
  each card sends its k largest keys to every card once. More keys than threads, k above 1,024 (above 256 on shards) or
  one card's overflowing list takes the bisection. Greedy rows and top_k=0 are unchanged. A sampler launch at top_k=20
  takes 180 us on a CMP (1,836 with the bisection), 90 us on the PRO (1,412) and a sharded call 91 us (1,090) in the
  card tests of an R&D build; decode under Measured. The per-thread-maximum bound is a design after Morrowmake
  TensorFold (Apache-2.0), design only; no code copied.
- **GPU split PP5_A4NX** (`--placement=pp5_a4nx`, opt-in, lossy). PP5's pipeline, plan and recipes over a hybrid map
  whose CMP layers' routed experts are A4NX and whose PRO layers keep the original format (the PRO has no A4NX
  kernels; `make_virtual_pack.py --original-layers`, [MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)).
  An A4NX layer's experts run on the CMPs' tensor cores at the full intermediate, with `--exl3_tc_form`'s operand (I8X2
  by default on the split); the attention, the shared experts and the PRO keep PP5's arithmetic. Without `--layout`
  the layout follows the map's original tail (`29-39` R5, `30-39` D30 or P30 under `--focus=prefill`, `31-39` B31,
  `32-39` P32; any other tail is refused, naming `--layout`), and an A4NX layer that a layout puts on the PRO is
  refused. exactness=exact is held (no reference recipe). Only a hybrid A4NX map is admitted. On the 2.2 bpw checkpoint
  it serves 11 sessions of 1M on the `30-39` map, 22 on `32-39` and 6 on `29-39` (Measured, R&D builds).
- **Hybrid A4NX maps on TP4_A4NX.** A map descriptor of `format_version` 3 names the layers whose routed experts stay
  original (`original_layers`), and a layer may hold w2 at another width than w1 and w3 (the tensor-core MoE's split
  entries). TP4_A4NX serves such maps, among them the 3.0 bpw delta pack
  [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB)
  (7 original layers, w1 and w3 at 2.5 bits with w2 at 3 on most others): on the 435-case golden corpus at 6 rows its
  top-1 agreement with the exact reference is 96.58 % (the 2.2 bpw map 93.89 %, TP4_EXL3's 2.9 bpw map 96.20 %), its
  perplexity 1.0368x of exact (1.0996x, 1.0446x). At 1M it fits one session, and only with `--wide_rows=1024`; a
  `--session_slots=max` refusal now names the sessions that `--wide_rows=1024` holds. `make_virtual_pack.py
  --digest-cache` digests only the extents a changed map moves. v0.0.10-beta reads descriptors of format 1 and 2 only.
- **Sharded BATCH draft rows without TP draft layers, and TP4_A4NX's BATCH fallback.** BATCH with
  `--batch_draft_rows=1` and `--tp_draft_shards=1` no longer needs `--tp_draft_layers=1`: the result card shares the
  batched draft's final rows and every rank verifies and cuts its own, and `--batch_draft_wide` 2 and 3 take the result
  card's draft layers over all its rows (drafts only). TP4_A4NX's concurrency=multiple set is tried again with
  `--tp_draft_layers=0` where the set alone holds fewer sessions than its floor, as TP4_FITQ's: on the 3.0 bpw map at
  65,536 tokens it holds 8 sessions on BATCH (the set alone 2, thin steps 5) and one at 1M. On the 2.2 bpw map the set
  holds 8 alone, so nothing changes there.
- **A concurrency=balanced serve at an explicit `--session_slots` count** from 2 to 8 whose thin steps the cards do not
  hold now asks the BATCH fit, its fallback knobs included, before refusing; the first that holds the count runs the
  command again on BATCH. Where none holds it, a line names the best fit before the refusal.
- **Lone-session drafting** (`--draft_lone_fixed`, default 1; 0 keeps the rate objective). On TP4_EXL3 and TP4_A4NX
  thin steps of several sessions draft at the rate objective; a step whose only live command is one session's now
  drafts at the fixed depth, as a one-session serve does. Drafts only: the verified tokens are the target's.
- **A4NX decode at running pointers** (`--a4nx_decode_pointer_steps`, default 1; `=0` restores the former kernel).
  The A4NX I8X2 decode tensor-core MoE products run their ring steps two a loop turn at running pointers (no
  per-step predicate or address from the step index): 161.5, 163 and 164.5 instructions a k step at K2, K2.5 and K3
  with one n8 group (174, 180 and 180), 177, 180.5 and 180.5 with two (241, 205 and 205). The same bits: every case of
  the A4NX forms card test equals the former kernel's byte for byte.
- **FITQ 1.0 and GPU split TP4_FITQ** (`--placement=tp4_fitq`, R&D, opt-in, never a default). The engine reads FITQ 1.0
  routed experts (weight format 7) from the format's specification ([FORMAT.md of
  github.com/Morrowmake/fitq](https://github.com/Morrowmake/fitq/blob/ab9047bd0d7e08dc67aaf22bc1521372d42b0604/FORMAT.md),
  CC-BY-4.0; its conformance vectors in `tests/engine/formats/fitq/fitq_codes_test.c`). TP4_FITQ is TP4_A4NX's settings
  over a FITQ map: the tensor-core MoE alone, I8X2 decode operands, relaxed numerics, no exact recipe. Its decode
  products take the lane stream by default (`--fitq_decode_k_order=3`: lane tiles over the trellis repacked in place at
  load), at two blocks a multiprocessor (`--fitq_decode_two_blocks=1`), their passes at running pointers
  (`--fitq_decode_pointer_passes=1`), and one gate/up operand row a row where every routed expert of a layer holds the
  same gate and up input signs (`--fitq_shared_operand_rows=1`); its prefill sums each operand row once
  (`--fitq_prefill_row_sums=1`) and its prefill GEMMs then run at two blocks (`--exl3_tcp_two_blocks=1`). Each gives the
  same bits, and its 0 (2, 1 or 0 for the k order) is the fallback. The FITQ decode kernels' design is after Morrowmake
  TensorFold (Apache-2.0), design only; no code copied.
- **The in-tree encoders** (`make encoders`: `build/encoders/lib{fitq_trellis_cuda,exl3_encode,a4nx_encode}.so`, for
  sm_80 and sm_120). FITQ: `fitq_encode.py` (the trellis search, a beam of windows a step, a code per layer and kind
  with `--plan`) and `fitq_ldlq.py` (block LDLQ from the engine's own captured routed rows, `DIAG_MOE_ROWS`: input
  Hessians on the cards' tensor cores, or as exact integer sums, or with their factor in one card call from the exact
  Gram (`ozaki_gram`); a closed-form row-scale refit (`--refit`), whose sums the library also forms on the cards
  (`fitq_refit`); the cooperative beam kernel `fitq_beam`, bit-identical to its normative CPU reference; resume record
  by record, deadlines, one recipe a file). A row decoded worse than all zeros is refused, after the scale-floor check
  of Morrowmake/fitq's trellis.py. `fitq_file.py` sizes a file's sign words with integer arithmetic and bounds a side at
  2^40; its test checks the specification's vectors (`make python_tests FITQ_VECTORS=<their folder>`). EXL3: the tile
  quantizer (`exl3_encode`, exact by default). A4NX: the tile search (`a4nx_encode`, exact or a wide beam). Every card
  search has a C11 CPU reference: host tests (96 cases) compare the references' outputs with SHA-256 fixtures in the
  four builds, and card tests hold each card search to its reference bit for bit on every visible card. No library is
  linked and no source is vendored.
- **Golden capture reduced on the cards** (`anemone capture --capture_store=topk64|scores`, `--capture_reference`):
  800 bytes a position instead of 517,120, or each position's KL, NLL and top-1 against a reference capture.

### Measured
Every row before the last table ran in R&D on 5-7 Dec 2026, on builds of the release branch's development line (each
comparison within one build), not on the release executable; the last table is executable 857e4e81's (source
`283fcb7b`), whose hot path is text-identical to the release executable's (Release check, P-asm).

T=1, top_k=20, seed 1234, each split's balanced serve (C8: eight streams at once, all), with
`--sampler_top_k_single=1` and, in brackets, `=0` (the bisection, v0.0.10-beta's sampler); every text identical at
both values, top_k=0 on the same build in the last column:

| Decode at T=1, top_k=20 (tok/s), R&D build | C1 | C8, all | C1 at top_k=0 |
| --- | ---: | ---: | ---: |
| TP4_EXL3 | 122.0 (91.1) | 260.4 (221.4) | 122.2 |
| TP4_A4NX | 121.8 (86.5) | 311.9 (256.8) | 127.3 |
| PP5 | 90.3 (67.6) | 237.2 (126.8) | 89.7 |

PP5_A4NX on the 2.2 bpw checkpoint at 1M, R&D builds, 5-6 Dec 2026 (prefill and decode in all; Fraser T=0 in all;
golden top-1 agreement with the exact reference at 6 rows, I8X2); PP5 on the original weights in the same window, 6
sessions: 4,789, 4,799 / 288.7, 4,366 / 89.3 and 176.7 / 427.8 / 444.3:

| PP5_A4NX map (layout) | Sessions of 1M | 256K prefill (tok/s) | 4 x 128K prefill / decode (tok/s) | 1M prefill / decode (tok/s) | Fraser C1 / C4 / C6 (tok/s) | Golden top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `30-39` (D30), balanced | 11 | 4,210 | 4,186 / 289.6 | 3,897 / 90.1 | 176.1 / 444.4 / 456.0 | 54 cases: 95.05 % |
| `30-39` (P30), `--focus=prefill` | 11 | 4,695 | 4,667 / 266.6 | 4,346 / 92.6 | 173.2 / 367.1 / 376.3 | 54 cases: 95.05 % |
| `32-39` (P32) | 22 | 3,398 | 3,454 / 300.6 | 2,972 / 89.3 | 169.9 / 426.8 / 453.0 | 435 cases: 94.22 % |
| `29-39` (R5) | 6 | 3,942 | 3,922 / 275.9 | 3,657 / 90.9 | 169.8 / 414.4 / 428.6 | 435 cases: 94.65 % |

TP4_A4NX on the 3.0 bpw map, 8 sessions of 65,536 tokens on BATCH with `--tp_draft_layers=0` (R&D build, 7 Dec
2026, Fraser T=0, the same texts); in brackets the former fallback form (`--tp_draft_shards=0 --tp_draft_layers=0
--batch_draft_wide=1`): C1 260.7 tok/s at 16.93 ms a step (248.1, 17.80), C4 444.2 in all (426.4), C8 563.2 in all
(539.7). `--draft_lone_fixed` on TP4_A4NX's 2.2 bpw map at 65,536 tokens, 8 sessions on thin steps (R&D build, 6 Dec
2026): Fraser C1 273.2 tok/s at 4.70 tokens a step (248.1 at 3.76 with 0), C8 214.4 tok/s in all (216.4, within its
batches' spread), T=0 texts equal 10 of 10.

The decode kernels on a CMP 170HX (R&D builds, card tests, 7 Dec 2026, every output byte-identical to the fallback's):

| Kernel, K2 / K2.5 / K3 | Default | Fallback, in brackets |
| --- | --- | --- |
| FITQ products (gate/up and down), 8 rows, `--fitq_decode_pointer_passes` (us) | 152.9 / 178.2 / 193.7 | (155.7 / 183.8 / 198.4) |
| FITQ products, 64 rows, `--fitq_decode_pointer_passes` (us) | 812.3 / 926.3 / 1,113.3 | (825.3 / 957.6 / 1,131.2) |
| FITQ decode call, 64 rows at K2, `--fitq_shared_operand_rows` (us) | 892.9 | (928.5) |
| A4NX I8X2 products, a k step with one n8 group, `--a4nx_decode_pointer_steps` (instructions) | 161.5 / 163 / 164.5 | (174 / 180 / 180) |

The A4NX call's time, each against the same card's reference call in its own pair (the card's clock moved between
pairs), fell by 10.0, 6.9 and 8.5 % at K2, K2.5 and K3 (3.4 to 16.0 % a case, none slower). The rows measured on
857e4e81 (source `283fcb7b`), whose hot path is text-identical to the release executable 162a65ea, on 8 Dec 2026:

| PP5 balanced, 1M, `--session_slots=max` | v0.0.11-beta, 857e4e81 (v0.0.10-beta's release executable in brackets) |
| --- | ---: |
| 1M prefill, one cold needle (tok/s) | 4,374.5 (4,368.9) |
| 1M decode after it, 1,024 tokens (tok/s) | 89.5 (90.1) |
| Four 1M prompts at once: prefill, all (tok/s) | 4,399.2 (4,382.2) |
| Four 1M prompts: first turns (s) | 930.1 (933.7) |
| Four 1M prompts: decode after it, all (tok/s) | 248.8 (260.9) |
| Needles found | 4 of 4 (4 of 4) |

The 1M decode row is the mean of two runs of each executable in one lease, in mirrored order (88.5 and 90.4 tok/s;
v0.0.10-beta's 91.2 and 89.0): single runs of one executable vary by about ±1.2 % there, and every run's prefill gave
4,366 to 4,379 tok/s. The other rows are a single run of each executable, 857e4e81's on 8 December and v0.0.10-beta's on
7 December, with no same-lease A/B.

### Fixes
- **`make lint` let through a help entry the release build refuses.** The release build compiles the native help with
  `-Werror=overlength-strings`, and an entry over 4,095 bytes (ISO C's literal limit) passed the help generator's check
  and the lints, then failed `make release`. The generator now measures each entry as the compiler joins it and names
  every entry over the limit, so `make lint` fails first.
- **The static analysis' findings of the FITQ and axes code:** a 3-bit fine group's word offset is widened before its
  multiply; the BATCH fallback's argument copies pass explicit pointer casts; the serve's dump thread is joined from the
  path it started on. The program limits and the cards compare as bytes with no padding in either.
- **Test-only:** the golden capture test sizes its kept reference path for its suffix (gcc 14's debug and thread builds
  refused it), the TC MoE card tests' offsets are widened and their sizes checked, the rerun expansion's words outlive
  the call, and the slot-width check takes a bitset word's bit by its `*_BITS_PER_WORD` constant.
- **The release review's fixes:**
  - PP5_A4NX refuses `--exl3_tc_form=2` and `3` at the parse, naming the knob, the split and why (its full
    intermediate takes FP16 or I8X2); they parsed and failed after the load with an unnamed status.
  - The help and the knob catalogue on the new splits: `--exl3_tc_form`'s I8X2 default on TP4_A4NX, TP4_FITQ and
    PP5_A4NX (read on PP5_A4NX without `--exl3_tc_moe`), `--placement`'s `tp4_fitq` and `pp5_a4nx`, exact numerics on
    PP5_A4NX, `--layout` on both pipeline splits.
  - `fitq_encode.py` resumes only a file whose header meta is this run's (another `--sign-seed`, plan or converter mixed
    its experts with the stored signs), as `fitq_ldlq.py` does; `fitq_sidecar.py` records each shard's inputs in its
    metadata, refuses a shard of other inputs, of no record or a base's link, and removes a failed shard's temporary
    file.
  - `fitq_ldlq.py` refuses a `--group` size below 1, which spun or raised.
  - The Ozaki moduli: a bound past 2^128 is refused before the shift, which wrapped from 2^21 rows at b 53 and gave
    too few moduli.

### Upgrade from v0.0.10-beta
Replace the executable. The model data, the 2.9 and 2.2 bpw maps and their descriptors and the storage profiles of
v0.0.10-beta are unchanged, and its documented commands parse (8 of 8 on the release executable). The new defaults:
- `--sampler_top_k_single=1` everywhere: sampling with 0 < top_k < vocabulary gives v0.0.10-beta's tokens, faster;
  `--sampler_top_k_single=0` gives its bisection.
- `--a4nx_decode_pointer_steps=1` on TP4_A4NX: the same bits.
- `--draft_lone_fixed=1` and `--batch_draft_wide`'s whole-row draft layers without TP draft layers change drafts
  only; `--tp_pipeline_timer_slack=1` changes when a TP coordinator's poll wakes, not what it runs.
- TP4_A4NX's BATCH fallback (`--tp_draft_layers=0`) is tried only where its set alone holds fewer sessions than its
  floor, which the 2.2 bpw map never does; a concurrency=balanced serve at an explicit `--session_slots` that
  v0.0.10-beta refused may now run on BATCH.
Hybrid A4NX maps and PP5_A4NX need a map made with this release's `make_virtual_pack.py`; FITQ maps need the
encoders (`make encoders`, [MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)).

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental.
- **PP5_A4NX and TP4_A4NX's hybrid maps are lossy and opt-in** (Measured, the golden rows); PP5_A4NX has no exact
  recipe, and its rows ran on R&D builds.
- **TP4_FITQ is R&D:** opt-in, never a default, no exact recipe, measured on R&D builds only. On the 54-case golden
  selection at 6 rows the in-tree t3 map (about 2.9 bits a weight, plain squared error) has NLL 0.139644 and top-1
  95.13 % (TP4_EXL3's 2.9 bpw map 0.115053 and 96.79 %).
- The EXL3 tile quantizer and the A4NX tile search are libraries with their tests: no converter of this release writes
  an EXL3 or A4NX map with them yet.
- The new decode kernels' rows are kernel and card-test rows; their serve rates are the release check's.
- Carried from v0.0.10-beta: TP4_A4NX's 2.2 bpw map is lossy (93.89 % top-1 on the 435-case corpus) and has no exact
  recipe; PP5's fast tier is lossy; auto-batching runs the command again once; `--prefill_order=4` applies only with
  the TP4_EXL3 and TP4_A4NX BATCH recipe; the 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; TP4_PRO serves
  at most 6 sessions and 1.5M session tokens; 18 static-analysis findings known since v0.0.8-alpha remain in the
  quality-check programs under `tests/check_cases/quality/`.

### Known debts (for v0.0.12)
- Carried from v0.0.10-beta: `anemone generate`'s exit status after a device error; TP4_PRO's fault when card 0 keeps
  under about 1 GiB after the arenas; BATCH's limit of 8 sessions; the auto-batching's forked fit and second start; a
  BATCH-only knob refused without `--concurrency=multiple`; the fixed draft block; PP5's fast tier's unmeasured rows;
  the PR layout's own golden capture; a stale `ANEMONE_CONCURRENCY_AUTO`; and the items v0.0.10-beta carried from
  v0.0.9-beta.

### Release check
The release executable (SHA-256 `162a65eab0ef457fc224db42ffcc020041c2b6ab1e11a14992fd18323ed866ac`, source
`8c2ea295124957f6f73c74ac45b0e001a61a1a95`, which prints `Anemone v0.0.11-beta`) was checked on the reference machine
before the tag, on 7 and 8 Dec 2026. The card tests, the golden set, identity and the 1M rows ran on executable
857e4e81 (source `283fcb7b`, the release source without the review's fixes), whose hot path is text-identical to the
release executable's (P-asm below).
- **CPU:** the base check at `4b66bf2a`, the release source without its version, help-text and review commits: every
  part of `make check` passed, run alone, 19 of 19 steps exit 0, none skipped; host tests 192 of 192 in the release,
  debug, thread and profile builds; cppcheck 0 findings (820, 822 and 820 files) and clang-tidy 0 findings (816, 817
  and 815 files). Rechecks at `283fcb7b` and at the release source: the lint (the help and axes generators included),
  the header check, the release, debug and profile builds with host tests 192 of 192 each, the python tests, cppcheck
  and clang-tidy (0 findings; at `283fcb7b` 820, 822 and 820 files and 818, 818 and 816 files) passed; at the release
  source a rebuild afterwards compiles nothing.
- **Repro:** a clean `make release` of a `git archive` export of the release source (`env -i`, an empty `HOME`, no
  visible GPU) gives the SHA-256 above: 124 CUDA modules, no warning.
- **Server profiles:** the release executable (no separate helper) parses the release's
  SERVER_PROFILE_COMMANDS.json, 8 of 8: the five arrays without data paths and three with their maps (EXL3 balanced,
  TP4_A4NX balanced and the EXL3 guard).
- **P-asm** against 857e4e81: 847 functions each, 843 identical; the 4 that differ are option and refusal code,
  `ds41f_tensor_refusals`, `model_refusals_none` and `model_written_none` (the refusal limit, 8 to 12) and
  `parse_arguments` (the `--numerics` text); the knob catalogues and usage lines differ as data. The hot set is
  text-identical. 857e4e81 against v0.0.10-beta's release executable (prefix 07c85f5e): 829 and 847 functions, 544
  identical, 283 differ, 2 only in v0.0.10-beta's and 20 only in 857e4e81; of the hot set, 51 functions differ in
  struct field offsets (+8 bytes) and 1 in padding alone.
- **On the release executable:** `--placement=pp5_a4nx` refuses `--exl3_tc_form=2` and `=3` while parsing (form 1
  parses); the three cold replays are equal to their records; the TP4_A4NX C1 texts are 8 of 8 equal to 857e4e81's, with
  0 device errors.
- **Card tests:** the release build's share of `make card_tests`, 76 of 76 programs exit 0.
- **Golden:** the 54 release prompts on PP5, 54 of 54 at L4 (FP16 pools) and 54 of 54 on the fast tier, equal to
  v0.0.10-beta's records.
- **Identity:** against v0.0.10-beta's release executable, every request equal. TP4_A4NX at 65,536 x max, 8 of 8 C1
  and its staggered batches equal to C1; with `--step_graphs=0` it serves, its batch 8 of 8. TP4_EXL3 2.9 bpw, 8 of 8
  C1, its staggered batch equal to C1. PP5 Fraser at T=0 3 of 3 and the image prompt, TP4_PRO 3 of 3, TP4_EXL3 3 of 3,
  TP4_EXL3 at 65,536 x 8 7 of 7 (BATCH 8) and TP4_A4NX at 1M 7 of 7 (BATCH 4); both start with at least those
  sessions. Served cold (cached_tokens 0), TP4_EXL3 at 1M and the TP4_EXL3 and TP4_A4NX commands at 65,536 x 8 give
  v0.0.10-beta's recorded tokens.
- **1M prefill and decode:** PP5 balanced on 857e4e81, the table under Measured.

## v0.0.10-beta

Anemone v0.0.10-beta adds GPU split TP4_A4NX, an opt-in split that serves the 2.2 bpw A4NX map of
DeepSeek-V4.1-Flash-1017 on the four CMP 170HX with four 1M sessions; TP4_EXL3 batching chosen at startup; concurrent
prefills of one length that share the prefill instead of waiting for each other; and PP5's fast tier, which keeps the
attention pools as the reference's FP4 records and fits twice the 1M sessions. On every split's default the outputs
equal v0.0.9-beta's on fixed T=0 inputs; TP4_A4NX and the fast tier are lossy and say so.

### Changes
- **GPU split TP4_A4NX** (`--placement=tp4_a4nx`, opt-in). TP4_EXL3's engine, recipes and auto-batching on the four
  CMPs over an A4NX map ([codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw](https://huggingface.co/codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw),
  2.2 bits a weight): 4 sessions of 1M fit where TP4_EXL3's 2.9 bpw map fits one. Choosing the split is the map's
  opt-in (no `--exl3_unrated_map`), and a map without A4NX matrices is refused on it. Its defaults are I8X2 decode
  operands (`--exl3_tc_form=1`) and relaxed numerics; it has no exact recipe (exactness=exact is held). It is lossy
  against the 2.9 bpw map: on the 435-case golden corpus at 6 rows, top-1 agreement with the exact reference 93.89 %
  (2.9 bpw: 96.20 %), NLL 0.169101, perplexity 1.184240 (1.0996x of exact; 2.9 bpw 1.0446x). It is a fast split of its
  own, never another split's default. PP5_A4NX is not in this release.
- **A4NX maps.** The engine reads the A4NX codebook (weight format 6: EXL3's bytes, four integer weights a trellis
  state) in every EXL3 kernel family, written from the format's text. `make_virtual_pack.py` writes A4NX maps from an
  A4NX checkpoint, with a version 2 descriptor that names each layer's codebook; mul1 maps keep version 1 and their
  kernels keep their instructions.
- **`--exl3_tc_form`** (experimental, lossy): the decode TC MoE's activations as FP16 (0, the default) or INT8 forms on
  A4NX layers: I8X2 (1, two planes), I8 (2) and I8_SPLIT (3). TP4_A4NX defaults to I8X2, whose golden numbers are within
  noise of FP16 operands' on the 54-case selection (NLL 0.159080 against 0.159054).
- **TP4_EXL3 batches by itself.** A concurrency=balanced serve (the default: no concurrency axis, or
  `--concurrency=balanced`) whose thin fit holds at most 8 sessions asks, before any thread, card or weight is opened,
  how many sessions the concurrency=multiple BATCH set fits (a forked child that runs the fit alone, at 2,048 and at
  1,024 wide rows), and where that is at least the thin count and 2, runs the command again once with that set; a BATCH
  set the command's own knobs refuse holds none (thin steps, no rerun). BATCH serves any count up to 8 (it needed
  exactly 8), and its fit keeps the step graphs out of the budget. `--session_slots=1`, `--concurrency=single`, explicit
  BATCH knobs or a pipeline depth other than 1 keep thin steps. TP4_EXL3's 2.9 bpw map at 1M stays one thin session
  (BATCH fits none); TP4_A4NX at 1M serves 4 on BATCH at 2,048 wide rows. The outputs are the thin steps' (T=0
  identity, Release check).
- **Concurrent prefills share chunks.** Under the shortest-first prompt orders (2 and 3, BATCH's), the prompt with the
  fewest tokens left leads, and the prompts whose tokens left exceed the leader's by at most the smaller of an eighth of
  the leader's whole length and the leader's own tokens left (at least one wide chunk) share chunks round-robin instead
  of finishing one after another, so four 1M prompts sent together get their first tokens together. Every prompt in
  that band has fewer tokens left than every prompt outside it and at most twice the leader's (or one wide chunk more),
  so no prompt takes a chunk ahead of one with fewer left outside its band (`--prefill_order_wait` still gives the
  oldest prompt one step after 16 in a row of others, as before): a prompt with under half as many tokens left still
  goes first, and a later prompt with over twice a nearly finished one's tokens left waits for it. `--prefill_order=4`
  keeps v0.0.9-beta's order 3 with its serial ties. Outputs are unchanged.
- **PP5's fast tier.** `--attention_pool_fp4=1` keeps each attention pool entry as the reference's 288-byte FP4 record
  (E2M1 codes and an E4M3 scale per 16 dims, rounded as the reference rounds them) in place of 1,024 bytes of FP16, so
  about twice the sessions fit: 12 of 1M on PP5's R5 layout where FP16 pools fit 6. It is lossy (the 435-case golden
  corpus at noise, dNLL +0.00029 with a standard error of 0.00050; at 1M context +0.0044 nats a token, about +0.4 %
  perplexity) and off by default; `--exactness=fast` on PP5 turns it on, with the PR layout under `--focus=prefill` (8
  sessions of 1M) and the depth-8 recipe's L4 under `--concurrency=multiple` (12 sessions). With the knob off the
  program is v0.0.9-beta's.

### Measured
Measured on the reference machine (the comparison matrix's V13) against v0.0.9-beta's release executable (SHA-256 prefix
df0a13c1). The rows that run BATCH (TP4_A4NX's, TP4_EXL3's documented command at 65,536 x 8, short prompts arriving into
a long one and prompts arriving into a nearly finished one) ran on the release branch's pre-fix executable (prefix
abdc7836, source 7d46f800, before the two thin TP fixes, the first two under Fixes) on 3 Dec 2026, v0.0.9-beta's beside
them. The PP5 rows and TP4_EXL3's 1M row ran on 2 Dec 2026 on the release branch's earlier executable (prefix cc50b71f,
source dfb94b3a), built before the last fixes: its code differs from the pre-fix executable's in two functions, the
prompt tie band, which their prompt orders (0 and 1) never read, and the fit oracle's answer to a BATCH set the command
refuses, and its help text differs ([VALIDATION.md](docs/VALIDATION.md)). The release executable (prefix 07c85f5e)
is built from the pre-fix executable's source with the two thin TP fixes (source f4d79d13); its own rows are the Release
check's of 7 Dec 2026. PP5 at 1M context with `--session_slots=max`, each profile a plain serve of its own defaults,
v0.0.9-beta's release executable run first (13:14 UTC) and last (16:23 UTC) in the same window. The 256K, 4 x 128K and
1M cells are one run each (the 1M decode over 1,024 tokens, a decode's rate its tokens over its own wall); Fraser cells
are medians of 3 (thinking off, T=0, 2,048 tokens; C4 and above the median of 3 batches' tokens over their wall, the
first token the median over their streams). The CMPs ran at their 150 W limit. Outputs were identical to v0.0.9-beta's
on 3 fixed Fraser T=0 requests on every default row (the Release check).

| PP5, 1M sessions, `--session_slots=max` | v0.0.9-beta, first / last | default (R5) | `--focus=decode` (L4) | `--focus=prefill` (Z8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 / 6 | 6 | 6 | 6 |
| 256K prefill, one cold needle (tok/s) | 4840 / 4794 | 4793 | 4364 | 5009 |
| 256K decode after it (tok/s) | 88.5 / 88.9 | 90.9 | 98.2 | 91.1 |
| 4 x 128K prefill at once, all (tok/s) | 4781 / 4770 | 4767 | 4447 | 4873 |
| 4 x 128K decode at once, all (tok/s) | 267.1 / 286.1 | 279.0 | 296.5 | 272.7 |
| 1M prefill, one cold needle (tok/s) | 4377 / 4382 | 4375 | 3691 | 4961 |
| 1M decode after it, 1,024 tokens (tok/s) | 87.2 / 89.7 | 89.4 | 88.8 | 88.4 |
| Fraser C1 (tok/s, median of 3) | 171.5 / 177.5 | 173.8 | 179.9 | 175.4 |
| Fraser C1 first token (ms) | 1516 / 1519 | 1527 | 1355 | 1496 |
| Fraser C4, all (tok/s, median of 3 batches) | 431.5 / 429.5 | 440.6 | 437.4 | 409.6 |
| Fraser C4 first token (ms) | 4568 / 4581 | 4591 | 4173 | 4704 |
| Fraser C6, all (tok/s, median of 3 batches) | 453.0 / 444.9 | 445.1 | 455.1 | 442.7 |
| Fraser C6 first token (ms) | 6130 / 6174 | 6094 | 5762 | 6479 |
| Three short Fraser prompts arriving 5/15/25 s into a 262K prefill, two repetitions: the short prompts' first token, median / worst, then the long prompt's first token | first run: 5.2 and 4.6 / 5.4 and 5.6 s, long 75 and 74 s; last run: 5.2 and 4.5 / 5.5 and 5.5 s, long 75 and 74 s | 5.2 and 4.6 / 5.5 and 5.4 s, long 75 and 74 s | 4.9 and 4.6 / 5.2 and 5.2 s, long 75 and 74 s | 5.6 and 4.7 / 5.9 and 5.6 s, long 84 and 82 s |

PP5's fast tier (`--exactness=fast`, lossy: the FP4 attention pool records), in the same window, against the default.
"Every session at once" is Fraser with as many streams as the serve has sessions (3 batches). On each fast serve, with
every other session streaming Fraser, the last session took a cold 1M needle and found its five keys.

| PP5's fast tier, 1M sessions, `--session_slots=max` | default (R5, FP16 pools) | `--exactness=fast` (R5) | `--exactness=fast --focus=prefill` (PR) | `--exactness=fast --concurrency=multiple` (L4, depth 8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 | 12 | 8 | 12 |
| 256K prefill, one cold needle (tok/s) | 4793 | 4459 | 6618 | 4083 |
| 256K decode after it (tok/s) | 90.9 | 94.3 | 85.9 | 89.3 |
| 4 x 128K prefill at once, all (tok/s) | 4767 | 4434 | 6300 | 4163 |
| 4 x 128K decode at once, all (tok/s) | 279.0 | 283.6 | 228.2 | 266.1 |
| 1M prefill, one cold needle (tok/s) | 4375 | 4128 | 6558 | 3485 |
| 1M decode after it, 1,024 tokens (tok/s) | 89.4 | 88.1 | 80.1 | 74.5 |
| Fraser C1 (tok/s, median of 3) | 173.8 | 170.8 | 158.5 | 165.5 |
| Fraser C1 first token (ms) | 1527 | 1607 | 1474 | 1423 |
| Fraser C4, all (tok/s, median of 3 batches) | 440.6 | 411.9 | 361.2 | 440.5 |
| Fraser C4 first token (ms) | 4591 | 4844 | 5029 | 4290 |
| Fraser C6, all (tok/s, median of 3 batches) | 445.1 | 435.5 | 411.7 | 452.4 |
| Fraser C6 first token (ms) | 6094 | 6398 | 6710 | 5694 |
| Fraser C8, all (tok/s, median of 3 batches) | - | - | - | 455.5 |
| Fraser C8 first token (ms) | - | - | - | 7148 |
| Fraser with every session at once, all (tok/s) | - | 456.8 | 415.9 | 465.4 |
| Fraser with every session at once, first token (ms) | - | 10932 | 8978 | 10012 |

`--concurrency=multiple` (pipeline depth 8), PP5 at 1M with `--session_slots=max`, Fraser T=0 streams as above:

| PP5 `--concurrency=multiple`, 1M sessions | v0.0.9-beta (depth 8) | v0.0.10-beta (depth 8) |
| --- | ---: | ---: |
| Sessions of 1M at startup | 6 | 6 |
| Fraser C4, all (tok/s, median of 3 batches) | 436.5 | 445.7 |
| Fraser C4 first token (ms) | 4106 | 4048 |
| Fraser C6, all (tok/s, median of 3 batches) | 452.0 | 454.7 |
| Fraser C6 first token (ms) | 5548 | 5413 |
| Fraser C8, all (tok/s, median of 3 batches) | 398.5 | 390.5 |
| Fraser C8 first token (ms) | 5628 | 5817 |

Four 1M sessions at once (the pre-production check: four cold ~1M-token needles sent together, then 256 tokens each at
once); TP4_A4NX's default runs them on BATCH at 4 sessions, chosen at startup. A prompt's first token is its first
turn's wall from the common send.

| 4 x 1M at once | PP5, v0.0.9-beta | PP5, v0.0.10-beta | TP4_A4NX, v0.0.10-beta |
| --- | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 | 6 | 4 |
| Four 1M prompts at once: prefill, all (tok/s) | 4,408 | 4,395 | 3,808 |
| Each prompt's first token, median / worst (s) | 928 / 928 | 931 / 931 | 1075 / 1075 |
| Decode after it, all (tok/s) | 285.8 | 275.1 | 243.7 |
| Needles found | 4 of 4 | 4 of 4 | 4 of 4 |

PP5's 4 x 1M decode (256 tokens a session, about 3.7 s) differs within run-to-run variation: v0.0.9-beta's release
executable decoded the same test at 266.8 tok/s in all on 1 Dec 2026 (its release notes) and at 285.8 in this window.
The PP5 default runs v0.0.9-beta's kernels (the same SASS) and settings, with the same outputs.

TP4_EXL3's 2.9 bpw map at 1M fits one thin session (BATCH fits none, so the serve keeps thin steps):

| TP4_EXL3, 2.9 bpw map, 1M | v0.0.9-beta | v0.0.10-beta |
| --- | ---: | ---: |
| Sessions of 1M at startup | 1 | 1 |
| 1M prefill, one cold needle (tok/s) | 3717 | 3713 |
| 1M decode after it, 1,024 tokens (tok/s) | 93.6 | 95.4 |
| Fraser C1 (tok/s, median of 3) | 224.7 | 230.3 |
| Fraser C1 first token (ms) | 1471 | 1466 |

Short prompts arriving into a long one (65,536 tokens x 8 sessions, on BATCH: a 52,905-token prompt, then three short
Fraser prompts sent 2, 6 and 10 s into its prefill, two repetitions; the short prompts' first tokens, then the long
one's, v0.0.9-beta's in brackets): TP4_EXL3's documented command (prompt order 0) 3.4, 11.9 and 12.7 s, the long 26.8 s
(3.4, 13.7 and 13.9 s, the long 27.9 s); 3.5, 13.7 and 13.9 s, the long 28.0 s (3.5, 13.7 and 13.9 s, the long 28.0 s);
TP4_EXL3 with its defaults at `--session_slots=8` (auto-batched, order 3) 1.8, 1.9 and 1.8 s, the long 22.2 s; 1.8, 1.9
and 1.8 s, the long 22.3 s; TP4_A4NX's documented command 1.8, 1.8 and 1.7 s, the long 20.0 s; 1.7, 1.8 and 1.6 s, the
long 20.0 s. The later short prompts' texts depend on the rows they share a step with, on both executables.

Prompts arriving into a nearly finished one (BATCH's order 3: a long prompt with few tokens left when a second prompt of
its length and a short one arrive; first tokens from their arrival; in brackets the release branch's earlier executable,
prefix cc50b71f, whose band compared whole lengths): TP4_A4NX at 1M with its defaults, 548,666-token prompts with 59,194
left and a 45,688-token prompt: the nearly finished prompt 28.7 s (46.2), the short one 13.4 s (13.4), the second long
one 167.7 s (167.9); 1,022,968-token prompts with 39,928 left and a 45,687-token prompt: 20.1 s (25.8), 24.8 s (37.9),
293.8 s (293.4). TP4_EXL3 with its defaults at 65,536 x 8, 52,909-token prompts with 5,357 left and a 6,917-token
prompt, two repetitions: 2.5 and 2.5 s (5.4 and 5.5), 5.5 and 5.5 s (8.8 and 8.9), 21.2 and 21.3 s (21.2 and 21.3).
Before the short prompt's first chunk the earlier executable had prefilled 55,296 tokens (TP4_A4NX's 1,022,968-token
pair) and 11,264 (TP4_EXL3) of the second long prompt; the pre-fix executable none.

Fraser T=0 at 512K (`--context_tokens=524288`, 11 sessions), 1 user, 10 repetitions, the earlier executable and
v0.0.9-beta's one after the other: median 178.9 tok/s (best 183.8) against 175.1 (best 184.1).

The documented balanced commands at 65,536 tokens x 8 sessions with the 5-6 Nov protocols (the README's tables; the
matrix's V13 gives every cell):

| Documented balanced command, 65,536 tokens x 8 sessions | TP4_EXL3, v0.0.9-beta | TP4_EXL3 | TP4_A4NX | PP5, v0.0.9-beta | PP5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Donor C1 structured (tok/s) | 315.7 | 315.5 | 375.6 | 247.6 | 247.6 |
| Donor C1 code (tok/s) | 228.0 | 227.5 | 276.3 | 190.7 | 190.6 |
| Donor C1 prose (tok/s) | 159.7 | 160.8 | 196.5 | 129.6 | 129.6 |
| Donor C8 structured, all (tok/s) | 865.8 | 865.9 | 995.0 | 805.9 | 806.2 |
| Donor C8 code, all (tok/s) | 598.3 | 598.1 | 739.0 | 547.4 | 547.4 |
| Donor C8 prose, all (tok/s) | 464.9 | 468.6 | 592.7 | 420.7 | 422.5 |
| Strict cold prefill, nine requests (tok/s) | 3160.0 | 3166.0 | 3713.0 | 4016.0 | 4006.0 |
| Fraser C1 per stream (tok/s) | 233.1 | 228.9 | 267.9 | 180.4 | 175.1 |
| Fraser C1 end to end (tok/s) | 196.0 | 192.8 | 224.6 | 158.7 | 154.5 |
| Fraser C1 first token (ms) | 1622.1 | 1622.2 | 1426.0 | 1509.1 | 1502.8 |
| Fraser C4, all, end to end (tok/s) | 301.5 | 303.4 | 373.1 | 422.6 | 435.4 |
| Fraser C4 first token (ms) | 6366.1 | 6368.8 | 5554.9 | 4530.3 | 4540.6 |
| Fraser C8, all, end to end (tok/s) | 359.0 | 362.5 | 438.1 | 453.4 | 453.7 |
| Fraser C8 first token (ms) | 12663.8 | 12631.7 | 11105.8 | 7501.3 | 7512.1 |
| Start to serving, median of the starts (s) | 31.4 | 31.4 | 46.5 | 19.2 | 19.2 |

TP4_A4NX's start (`--session_slots=8 --concurrency=balanced`) ran again once on BATCH (ready in 46.5 s, both starts);
its A4NX map read from one NVMe copy (no replica), where TP4_EXL3's 2.9 bpw map read from two.

Thin TP serves with several sessions, `--prefill_prompt_chunks=1` (the default) against `--prefill_prompt_chunks=0` (in
brackets), TP4_A4NX's 2.2 bpw map at 65,536 tokens with `--card_memory_kept_free_mib=1024` (40 thin sessions, every step
graph kept; the default resolves 42), Fraser T=0 streams of 2,048 tokens (tokens over the batch's wall from its first
send: the median of 3 batches sent at once, the mean of 2 sent 3 s apart; the 90th-percentile first token over their
streams), measured in R&D on 7 Dec 2026 on an executable of the later development line with the same prompt-chunk
scheduling: eight streams sent at once, 216.5 tok/s in all (216.5), the 90th-percentile first token 10.47 s (10.41 s),
24 of 24 streams giving their single-session text (24 of 24); eight streams sent 3 s apart, 216.2 tok/s in all (178.9),
the 90th-percentile first token 1.70 s (16.23 s), 16 of 16 (2 of 16). On the pre-fix executable (prefix
abdc7836, source 7d46f800, before these two fixes) with both fixes' knobs, the streams of two staggered batches of 8 at
42 sessions each gave their single-session text (16 of 16; 2 of 16 with the launch knob alone); the Release check
of 7 Dec 2026 gives the release executable's own rows.

### Fixes
- **TP splits running eager stopped with a launch failure.** With `--step_graphs=0`, or once a card's step graphs fill
  its memory (the startup says `step graphs: full on card ...`), the step thread enqueued each card's eager launches one
  card after another: a card's launch queue filled, its enqueue blocked, and the next card's part of a collective was
  never enqueued (`CUDA_ERROR_LAUNCH_FAILED` at the exchange's deadline). TP4_A4NX's defaults at 65,536 tokens with
  `--session_slots=max` (42 thin sessions, card 0's graphs full) stopped this way, as did TP4_EXL3 and TP4_A4NX at
  65,536 tokens with `--step_graphs=0`. Startup now starts a launch thread a card (`--tp_parallel_launch=1`'s: the same
  launches on each card in the same order, the same outputs) whenever a TP split runs segments eager; a split whose
  graphs all fit keeps the step thread's launches.
- **A thin TP serve's T=0 outputs depended on when its prompts arrived.** On a TP split running thin steps with more
  than one session, a prompt that arrived while other sessions decoded had its prefill chunks in their decode steps, in
  the thin program's forms, so its T=0 text was not the one it gives alone: of 16 Fraser streams sent 3 s apart to
  TP4_A4NX at 65,536 tokens, 2 gave their single-session text. Such serves now keep prompt chunks out of the decode
  steps (`--prefill_prompt_chunks=1`, PP5's default since v0.0.9-beta), also where `--session_slots=max` resolves to
  several sessions: 16 of 16. A request served alone gives the same text either way; BATCH keeps its own steps.
- **TP4_EXL3 served several sessions one at a time by default.** A serve without axis flags ran its thin recipe whatever
  the session count (v0.0.9-beta's Limits: eight structured donor streams at 65,536 x 8 gave 309.6 tok/s in all, as one
  stream at a time), and `--concurrency=multiple` ran BATCH only at exactly `--session_slots=8`. BATCH now serves any
  count up to 8 (`--session_slots=max` taking the fit's count up to 8, the fit keeping BATCH's step graphs out of the
  session budget), and a concurrency=balanced serve (the default) takes it by itself (Changes).
- **Prompts of one length were prefilled one after another** under BATCH's shortest-first orders: in R&D, four 1M
  prompts sent together on the A4NX map finished at 292, 583, 874 and 1,163 s (order 2; order 3's worst 1,162.7 s);
  they now share chunks and get their first tokens together (the band on tokens left, Changes).
- **The native usage** named `--prefill_order` values 0 to 3 only and order 2 "prompts one at a time"; it names 4 and
  the band of prompts with about as many tokens left, and lists `--attention_pool_fp4`.
- **`make card_tests` as written** stopped at the first card test that needs one visible card (the image-routing,
  index-select-split, vision and vision-merge tests refuse more): those four now run on each CMP 170HX and RTX PRO 6000 alone, as the trunk
  tests do, plainly and under compute-sanitizer.

### Upgrade from v0.0.9-beta
Replace the executable. The model data, the 2.9 bpw EXL3 map and its descriptor and the storage profiles of
v0.0.9-beta are unchanged, and its documented commands parse and give the same outputs on fixed T=0 inputs. Three
defaults change how a serve runs, not what a request sent alone answers, and one axis value changes its answers:
- A TP4_EXL3 serve with concurrency=balanced (the default: no concurrency axis, or `--concurrency=balanced`) whose thin
  fit holds 1 to 8 sessions now runs again once on BATCH where BATCH fits at least the thin count and 2 (a line says so
  at startup). `--concurrency=single`, `--pipeline_steps=2` or `--session_slots=1` keep v0.0.9-beta's thin steps.
- Prompts with about as many tokens left share chunks under prompt orders 2 and 3; `--prefill_order=4` gives
  v0.0.9-beta's order 3 on the BATCH recipe.
- A TP serve on thin steps with more than one session keeps prompt chunks out of the decode steps
  (`--prefill_prompt_chunks=1`), so a prompt arriving while others decode gets the text it gets alone;
  `--prefill_prompt_chunks=0` keeps the former mixed steps. The snapshot identity holds the knob's resolved value, so
  such a serve's saved sessions (`--session_directory`) are removed and recomputed, not reused, when its slot count
  moves between one and several; so are those a v0.0.9-beta serve of several slots saved.
- PP5's `--exactness=fast`, an empty set in v0.0.9-beta (its balanced tuple), now takes the lossy FP4 pool records
  (`--attention_pool_fp4=1`) and, with `--focus=prefill`, the PR layout, whose outputs differ (Limits);
  `--exactness=balanced`, or no exactness axis, gives v0.0.9-beta's outputs.
TP4_A4NX needs an A4NX map, made from the A4NX checkpoint with `make_virtual_pack.py`
([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)); PP5's fast tier needs nothing new.

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental.
- **TP4_A4NX is lossy and opt-in.** Its map holds 2.2 bits a weight: on the 435-case golden corpus at 6 rows its top-1
  agreement with the exact reference is 93.89 % (the 2.9 bpw map's TP4_EXL3: 96.20 %) and its perplexity 1.0996x of
  exact (1.0446x). Its outputs are not TP4_EXL3's. It has no exact recipe, and its rows are TP4_EXL3's recipes measured
  on the A4NX map (1-2 Dec 2026); its golden numbers were captured on an R&D build of the same kernels.
- **PP5's fast tier is lossy.** The FP4 pool records cost +0.0044 nats a token at 1M context (about +0.4 % perplexity),
  at noise on the golden corpus; under `--focus=prefill` the PR layout changes which layers the PRO holds, so its
  outputs differ again (native PRO arithmetic). The fast base's single-session rate is below the default's (Measured).
- **Auto-batching restarts the command once.** A TP4_EXL3 or TP4_A4NX serve that takes BATCH by itself runs its first
  start up to the thin fit, then executes the command again with the BATCH set; the first start's work before the fit
  (about 1 s here) is spent twice, and a start at 2,048 wide rows loads larger programs and graphs. The decision uses
  the same fit as BATCH's own. A BATCH set the command's own knobs refuse (the BATCH row's `--prefill_order=3` with
  `--prefix_reuse_exact`, `--session_fork` or `--prefill_prefix_stable`) holds none: thin steps, no rerun. A late,
  failed or crashed fit oracle leads to the BATCH rerun all the same, which checks its own fit and runs the command a
  third time with thin steps where BATCH is refused or holds fewer than its floor; a line says so at each step.
- `--prefill_order=4` (serial ties) applies only with the TP4_EXL3 and TP4_A4NX BATCH recipe; `--prefill_order=2`
  elsewhere now shares chunks among prompts with about as many tokens left, and no knob gives v0.0.9-beta's serial ties
  for it.
- The README's comparison tables give Anemone's columns as measured on 2-3 Dec 2026 with the documented commands and the
  5-6 Nov protocols, the CMPs at 150 W (the 6 Nov runs set 180 W); the peers keep their dates.
- Carried from v0.0.9-beta: the 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1` and its default at 1M (2 x 1M)
  is unmeasured; TP4_PRO serves at most 6 sessions and 1.5M session tokens and refuses a start whose card 0 keeps under
  1280 MiB after the arenas (the table in v0.0.9-beta's Limits); the default recipe's Fraser C1 first token is above
  v0.0.8-alpha's; 18 static-analysis findings known since v0.0.8-alpha remain in the quality-check programs under
  `tests/check_cases/quality/`.

### Known debts (for v0.0.11)
- `anemone generate` should exit with a failure status after a device error (it exits 0 today).
- TP4_PRO's fault when card 0 keeps under about 1 GiB after the arenas: under compute-sanitizer a trap in the kernel
  `exact_ring` at its status check after the ring. Its cause is not known yet; TP4_PRO's cap (6 sessions, 1.5M session
  tokens) and its floor (1280 MiB) keep a serve out of it, as in v0.0.9-beta.
- BATCH serves at most 8 sessions (its round table): a TP4_EXL3 or TP4_A4NX serve whose thin fit holds more than 8
  stays on thin steps (TP4_A4NX at 512K and shorter contexts, the 2.9 bpw map at 64K). BATCH should take any count.
- The auto-batching decision runs a forked child for the BATCH fit and then executes the command again; an in-process
  re-resolve of the options would avoid the second start's cost (about 1 s here, 3.5 s more for the 2,048-row load and
  graphs) and the internal environment word.
- A BATCH-only knob (for example `--batch_step_us`) on a TP4_EXL3 or TP4_A4NX serve without `--concurrency=multiple` is
  refused at parse ("BATCH's own: give --batch_rows"), as in v0.0.9-beta, even where the serve would run again on
  BATCH; give `--concurrency=multiple` with it. The auto-batching rerun should take such a knob.
- The draft block is fixed per recipe (5 by default, 7 an option); it should adapt to the session's measured
  acceptance.
- PP5's fast tier is measured on its balanced, focus=prefill and concurrency=multiple rows; its concurrency=single,
  focus=decode and multiple-with-a-focus rows run the same settings unmeasured.
- The PR layout (`--exactness=fast --focus=prefill`) changes which layers the PRO holds, so its outputs differ from the
  FP4 records' golden capture on L4; its own golden capture is to do (R&D: -0.0002 ± 0.0005 nats against FP16 pools).
- PP5_A4NX (the CMP layers in A4NX, the PRO's layers in the original FP4) is not in this release.
- A stale `ANEMONE_CONCURRENCY_AUTO` in the environment (the auto-batching rerun's internal word, which the engine
  unsets before it runs again) makes every command but `help` refuse ("axes refused: ANEMONE_CONCURRENCY_AUTO is
  internal to a concurrency=balanced serve's rerun ...: unset it"); only generate, capture and serve should read it.
- Carried from v0.0.9-beta: the served-count refusal's exit status and second line; the pipeline schedule knobs' silence
  where they are inert; the side-copies mailbox's failure line; a side download's reader registration; the index scan's
  card test of a four-row group of one session; a card worker's drain after a pipeline failure; the two benchmark-harness
  items of v0.0.8-alpha's hot-path proof.

### Release check
The release executable (SHA-256 prefix 07c85f5e, source f4d79d13, the pre-fix executable's source with the two thin
TP fixes) was checked on the reference machine before the tag, on 7 Dec 2026.
- **CPU:** at the release source every part of `make check` passed, 11 of 11 (14 of 14 steps with the prelude,
  the release build and the reproducibility comparison; clang-tidy 0 findings over 2,306 runs on 770 files; cppcheck
  770, 768 and 768 files), with no archived file changed; the server-profile parser
  check passed 8 of 8.
- **Repro:** a fresh build of the release source with the BUILD.md commands gives the SHA-256 above
  (`07c85f5ea2c1b43ca199298c9ea8ee287fc98ce854f44f1314e333159ce99bb2`) in each of two trees.
- **P-asm** against the pre-fix executable: 790 of 827 functions identical, 37 differ, 2 only in the release executable
  (`step_launchers_start` and `server_close`, unchanged in source and inlined in the pre-fix executable);
  `stepping_thread` and the flight functions are identical; `card_worker` and `card_tables` differ in layout alone, and
  `step_submit`, its source unchanged, in register allocation, instruction order and branch layout.
- **Card tests:** the release build's share of `make card_tests`, 63 of 63 programs (the debug, profile and
  compute-sanitizer shares: the pre-fix executable's check below).
- **Golden:** the 54 release prompts on PP5 give the pre-fix executable's tokens, 54 of 54 at L4 and 54 of 54 on the
  fast tier.
- **Identity:** TP4_A4NX at 65,536 x max, 8 of 8 C1 and two staggered batches equal to C1 (8 of 8 each); with
  `--step_graphs=0` it serves the same tokens. TP4_EXL3 2.9 bpw, 8 of 8 C1 equal to the pre-fix executable run with
  `--tp_parallel_launch=1 --prefill_prompt_chunks=1`, its staggered batch equal to C1. Against the pre-fix executable:
  PP5 Fraser at T=0 3 of 3 and the image prompt (also equal to v0.0.9-beta), TP4_PRO 3 of 3, TP4_EXL3 3 of 3, TP4_EXL3
  at 65,536 x 8 7 of 7 (BATCH 8) and TP4_A4NX at 1M 7 of 7 (BATCH 4). The measured TP rows (TP4_A4NX's four 1M prompts
  and its command at 65,536 x 8, TP4_EXL3 at 1M and its command at 65,536 x 8) start with their measured runs' step
  graphs on every card, none full (no launch thread); TP4_EXL3 at 1M and both commands at 65,536 x 8 give their measured
  requests' tokens again, served cold.
- **1M prefill and decode:** PP5 balanced, single runs on 7 Dec 2026 while a build of another branch still ran on the
  CPU: 1M prefill 4,368.9 tok/s and decode 92.6 tok/s (v0.0.9-beta's release executable on 2 Dec 2026, first and last in
  the Measured window: 4,377 and 4,382 tok/s, 87.2 and 89.7 tok/s); four 1M prompts, prefill 4,382.2 tok/s, first turns
  in 933.7 s, decode 260.9 tok/s over a 3.9 s window (v0.0.9-beta's recorded runs 266.8 to 285.8 tok/s), needles 4 of 4.

The pre-fix executable (SHA-256 prefix abdc7836, source 7d46f800) was checked on the reference machine on 2 and 3 Dec
2026; its rows stand as measured.
- **CPU:** every commit since v0.0.9-beta built fresh in release, debug, thread and profile with the kernels (1,245
  programs and kernel modules at its source), with no diagnostic, every goal made and the tree clean. At every
  code commit the host tests of what this release changes pass (38 programs: the axes, session fit, split, split-card,
  program dump, descriptor, A4NX, EXL3, plan, attention, prompt-order, parser and fuzz tests), and so do the python
  tests (the axis registry, golden scoring, map producer, oracle, structural and slot-width tests) at every commit. At
  its source every part of `make check` passed: the lints, the header check (3 x 292), cppcheck and clang-tidy
  in the three hook combinations with nothing found, the layering, the no-model and second-model builds, every host
  suite in the four builds (736 runs), the python tests, the release audit and the self test. The check cases hold
  v0.0.8-alpha's 18 findings and no new one. The executable built fresh at that source (SHA-256 prefix
  abdc7836) is the one the identity rows, the TP4_A4NX rows, the TP4_EXL3 and TP4_A4NX documented commands at 65,536 x 8
  and the prompt-arrival tests ran on (Measured). Every documented serve command passes the parser (8 of 8, the TP4_A4NX
  profile with its map among them).
- **Kernels:** every function of v0.0.9-beta's 122 release kernel modules (869) has the same SASS in the pre-fix
  executable's, instruction for instruction, the mul1 EXL3 entries among them; the 267 new functions are the A4NX
  entries, the INT8 forms and the FP4 pool records' entries. The EXL3 modules are byte-identical to the R&D build's that
  captured the A4NX map's golden numbers, and every kernel function (1,136) is the same as in the executable the PP5
  rows ran on.
- **P-asm** (the hot-path assembly comparison, VALIDATION.md) against v0.0.9-beta's release executable: of the hot set
  and its closure, card_worker and the encoder's two entries are identical; the 37 names that differ (38 functions, two
  of them named `file_read`) are named there: 14 in layout alone, 18 in field offsets alone (each command's record grew
  by 8 bytes for the prompt tie band's turn), one in offsets and registers, two in instruction order with their sources
  unchanged, and three by intended code (the scheduler's `prompt_head` and `flight_taken_off`, the EXL3 descriptor's
  file reader). Against the executable the PP5 rows ran on, two functions differ in code, `prompt_head` (the tie band)
  and `main` (the fit oracle's child); 816 others differ in addresses alone and 21 are identical.
- **Card tests:** `make card_tests` as written, each build's share in its own window: release 63 of 63 plain at its
  source; profile 63 of 63 plain, the one-card trunk tests on each CMP alone and the four one-card vision,
  image-routing and index tests on every card alone, the compute-sanitizer pass over the profile build (63 programs in
  77 runs, each with 0 errors) and the debug share at the branch's earlier commits, whose kernels and card tests are
  its source's (no kernel or card-test source changed since): debug 63 of 63 once the two EXL3 TC forms card tests'
  job tables stop at their capacity (a test-only fix in the release source; before it the debug
  `ds41f_exl3_tc_forms_card_test` stopped on an AddressSanitizer read one record past a full job table, on the slabs of
  this release's A4NX cases; the engine is unaffected), the two fixed programs also passing in release and profile and
  under compute-sanitizer (2 runs, each with 0 errors).
- **Identity:** on the pre-fix executable, three fixed-nonce Fraser T=0 requests at 524,288 tokens a session against
  v0.0.9-beta's release executable: PP5's default (and the image chat golden request's answer), `--focus=decode`,
  `--focus=prefill` and `--concurrency=multiple`, TP4_PRO and TP4_EXL3 (2.9 bpw, thin) 3/3 each. TP4_EXL3 at 65,536 x 8
  with its defaults (the serve printed `concurrency=balanced: BATCH serves 8 sessions` and reran once) gives the same
  whole texts as v0.0.9-beta's serve and as the previous build's: three nonces one after another and four at once, 7 of
  7. TP4_A4NX at 1M with its defaults (BATCH at 4 sessions) gives the previous build's texts, 7 of 7, which equal the
  A4NX R&D build's. The FP4 pool on the 54-case golden selection at R = 6: the default equals v0.0.9-beta case by case
  (54 of 54); `--exactness=fast` equals the storage's R&D capture (54 of 54).
- **Fit oracle:** a TP4_EXL3 serve at 65,536 x 8 whose own knobs refuse the BATCH set (`--prefix_reuse_exact=1` or
  `--session_fork=1`, with `--prefill_first=1` so that its thin steps parse at 8 sessions) printed `BATCH holds 0 (its
  fit oracle, 0 at --wide_rows=2048), under its floor of 8: thin steps, no rerun` and no refusal, and served after one
  start (36.4 s); the release branch's earlier executable (prefix cc50b71f) printed the oracle child's refusal, ran the
  command again with the BATCH set, which refused it, and a third time with thin steps (38.4 s).
- **1M sessions, Fraser, speed:** the Measured tables: the PP5 rows and TP4_EXL3's 1M row on the release branch's
  earlier executable (prefix cc50b71f, 2 Dec 2026), the rows that run BATCH on this one (3 Dec 2026), v0.0.9-beta's
  release executable run first and last in the PP5 window and beside TP4_EXL3's documented command.

## v0.0.9-beta

Anemone v0.0.9-beta is the first beta: a faster PP5 for long prompts and for several users at once, with the same
outputs. The indexer's scan of the compressed keys runs nearly twice as fast, and the per-card pipeline gains a schedule
for layouts that hand rows back to an earlier card, with two new layouts (R5 and Z8) and v0.0.8-alpha's L4 chosen by the
axis flags. Every measured change is the same bits: on fixed T=0 inputs the outputs equal v0.0.8-alpha's.

### Changes
- **PP5's default recipe** (a serve or generate without axis flags) is the R5 layout (layers 8–13 and 21 on card 1,
  14–20 on card 2), v0.0.8-alpha's draft block 5 (`--draft_block=5 --draft_positions=5`) with session acceptance 6
  (`--draft_session_acceptance=6`), and the pipeline's diagonal order with the arrival gate on front steps
  (`--pipeline_order=diagonal --pipeline_arrival=front`).
- **`--focus=decode`** on PP5 keeps v0.0.8-alpha's L4 layout and its draft (cost-priced depth, session acceptance 6,
  block 5) with the new schedule; **`--focus=prefill`** takes the Z8 layout, the arrival gate on every step, side copies
  of large hand-offs and retirement by mark, on the default's draft.
- **Draft block 7 is an option, not the default.** `--draft_block=7 --draft_positions=7` on the default recipe measured
  13-16 % faster on the 5-6 Nov donor decode's code prompts and 3-12 % faster on long outputs at 1M, but 7-9 % slower on
  its structured (counting) prompts, against v0.0.8-alpha's default (the draft A/B under Measured); give the two knobs
  to run it.
- **Four pipeline schedule knobs**, each the same bits, inert on the TP splits: `--pipeline_order=oldest|diagonal`,
  `--pipeline_arrival=queued|front|all`, `--pipeline_retire=drain|mark` and `--side_copies=off|large|all`. Their raw
  defaults are v0.0.8-alpha's schedule; the axis tables give PP5 its measured values, and an explicit knob overrides
  them. Startup prints the schedule (`pipeline: depth N pipeline_order=...`) and, with side copies, the cards that
  opened them.
- **The index scan** holds a row's queries in registers and shares each key tile across four rows: the kernel 1.85x, a
  1M prefill on PP5 1.21x by itself, on every split.
- **PP5 serves keep prompt chunks out of the decode steps** (`--prefill_prompt_chunks=1` in every PP5 serve row but the
  exact reference). A prompt that arrives during a long prefill now gets its chunks between the long one's: in R&D,
  three short Fraser prompts arriving 5, 15 and 25 s into a 262K prefill got their first token in 5.5-5.7 s (median;
  about 55 s with the knob off in the same R&D build), and the long prompt shares the turns (in that build 80-83 s on R5
  and 95-102 s on L4 against 83 s with the knob off). On the release against v0.0.8-alpha (the table under Measured):
  the short prompts' first token 4.6-5.3 s (median; worst 5.2-5.8 s) on every profile against 4.7-55.4 s (worst
  59.3-70.4 s), and the long prompt's 74-75 s by default, 74-75 s with `--focus=decode` and 82-84 s with
  `--focus=prefill`, against 77-143 s. On L4 with draft block 7 and session acceptance 6 it gave Fraser C4 +3.3 % and
  C6 +5.6 %, C1 at noise;
  the outputs stay the same. `--prefill_prompt_chunks=0` restores the mixed rows.
- `ds41f_index_scan_time` (tools/models/deepseek_v41_flash/measure/) times the engine's own scan launch.
- **`--concurrency=multiple` on PP5** keeps its pipeline depth 8, now with the new schedule and prompt chunks: 1.37x
  v0.0.8-alpha's multiple row at C6 with the first token in less than half the time, 1.08x at C8 and 0.98x at C4 (the
  table under Measured). On the pre-release build at the base depth 5 the row gave less at C8 (367.8 against 394.9 tok/s
  at depth 8), so depth 8 stays.
- **`--original_head_offload`** (experimental) plans on the L4 layout alone: with it a run takes L4 in place of the axis
  layout and says so on stderr; a `--layout` given that is another is refused.
- **Failures say why.** A failed CUDA driver call is written with the call, the card and the error name in every build,
  a refused launch with its kernel or graph, and the engine's first failure with its status; before, a release build
  wrote nothing and a request answered only "the engine failed".

### Measured
Measured on the release's executable (SHA-256 prefix df0a13c1) on 1 Dec 2026 on the reference machine (the comparison
matrix's V11): PP5 at the default pipeline depth 5, 1M context, `--session_slots=max` (6 sessions), each profile a plain
serve of its own defaults, v0.0.8-alpha's release executable run first (01:09 UTC) and last (03:30 UTC) in the same
window; a ratio is against the mean of those two runs, above 1 better. `--focus=decode` ran on the build before the base
took session acceptance 6 (prefix acf28054), whose `--focus=decode` row gives the same settings. The 256K, 4 x 128K and
1M cells are one run each (the 1M decode over 1,024 tokens, a decode's rate its tokens over its wall); Fraser cells are
medians of 3. Outputs were identical to v0.0.8-alpha's on 3 fixed Fraser T=0 requests on every row (the Release check).

| PP5, 1M sessions, `--session_slots=max` | v0.0.8-alpha, first / last | default (R5) | `--focus=decode` (L4) | `--focus=prefill` (Z8) |
| --- | ---: | ---: | ---: | ---: |
| Sessions of 1M at startup | 6 / 6 | 6 | 6 | 6 |
| 256K prefill, one cold needle (tok/s) | 4010 / 3979 | 4739 (1.19x) | 4324 (1.08x) | 4940 (1.24x) |
| 256K decode after it (tok/s) | 78.8 / 79.6 | 91.5 (1.15x) | 83.3 (1.05x) | 85.0 (1.07x) |
| 4 x 128K prefill at once, all (tok/s) | 4245 / 4223 | 4747 (1.12x) | 4440 (1.05x) | 4836 (1.14x) |
| 4 x 128K decode at once, all (tok/s) | 253.9 / 252.4 | 270.8 (1.07x) | 291.7 (1.15x) | 276.4 (1.09x) |
| 1M prefill, one cold needle (tok/s) | 3047 / 3042 | 4350 (1.43x) | 3680 (1.21x) | 4929 (1.62x) |
| 1M decode after it, 1,024 tokens (tok/s) | 80.2 / 78.8 | 91.3 (1.15x) | 90.6 (1.14x) | 87.7 (1.10x) |
| Fraser C1 (tok/s, median of 3) | 174.6 / 170.6 | 176.0 (1.02x) | 178.6 (1.03x) | 167.6 (0.97x) |
| Fraser C1 first token (ms) | 1372 / 1375 | 1533 (0.90x) | 1355 (1.01x) | 1502 (0.91x) |
| Fraser C4, all (tok/s, median of 3 batches) | 411.4 / 394.5 | 427.1 (1.06x) | 443.0 (1.10x) | 407.9 (1.01x) |
| Fraser C4 first token (ms) | 4424 / 4444 | 4643 (0.95x) | 4190 (1.06x) | 4713 (0.94x) |
| Fraser C6, all (tok/s, median of 3 batches) | 427.6 / 431.3 | 448.8 (1.04x) | 451.3 (1.05x) | 438.4 (1.02x) |
| Fraser C6 first token (ms) | 6476 / 6360 | 6122 (1.05x) | 5766 (1.11x) | 6482 (0.99x) |
| Three short Fraser prompts arriving 5/15/25 s into a 262K prefill, two repetitions: the short prompts' first token, median / worst, then the long prompt's first token (repetition 1 and repetition 2) | first run: 5.4 and 53.4 / 61.1 and 60.1 s, long 79 and 81 s; last run: 55.4 and 4.7 / 59.3 and 70.4 s, long 77 and 143 s | 5.1 and 4.6 / 5.5 and 5.5 s, long 75 and 74 s | 4.9 and 4.6 / 5.2 and 5.2 s, long 75 and 74 s | 5.3 and 4.9 / 5.8 and 5.5 s, long 84 and 82 s |

`--concurrency=multiple`, on the release candidate's executable (prefix bd0bd87e; the release keeps the row's settings)
and v0.0.8-alpha's on 30 Nov 2026 (21:32 to 21:43 UTC): PP5 at 1M with `--session_slots=max`, Fraser T=0
streams (thinking off, 2,048 tokens), the median over 3 batches of each batch's tokens over its wall, and the median
first token over the batches' streams.

| PP5 `--concurrency=multiple`, 1M sessions | v0.0.8-alpha | v0.0.9-beta (depth 8) |
| --- | ---: | ---: |
| C4 all (tok/s) | 446.0 | 435.2 (0.98x) |
| C4 first token (ms) | 4272 | 4112 (1.04x) |
| C6 all (tok/s) | 333.8 | 456.3 (1.37x) |
| C6 first token (ms) | 12199 | 5517 (2.21x) |
| C8 all (tok/s) | 362.0 | 389.6 (1.08x) |
| C8 first token (ms) | 6324 | 5616 (1.13x) |

The default's draft, from a 2x2 A/B in one window (1 Dec 2026, 01:57 to 02:55 UTC) on the fixed build before the base
took session acceptance 6 (SHA-256 prefix acf28054; the PP5 default recipe with the draft knobs given: block 5 or 7 with
session acceptance 0 or 6, run interleaved with the first repeated last, v0.0.8-alpha's default first and last): the
donor decode (the 5-6 Nov matrix's client, 400 tokens,
T=0) at 65,536 tokens x 8 slots, one pass, C1 the median stream of 5 runs and C8 all streams' tokens over the batch's
wall, the median of 3; then at 1M with `--session_slots=max` Fraser C1 (median of 3) and C4 (all, median of 3 batches),
4 x 128K at once (256 tokens each) and one 1M needle (1,024 tokens). v0.0.8-alpha's 1M cells are the mean of its two
runs (within 2.4 %). The full four-draft table is the matrix's
[V12](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md#v12-v009-beta-the-5-6-nov-benchmarks-again-every-release-on-the-6-nov-commands-1-dec-2026).

| PP5 default recipe | v0.0.8-alpha | v0.0.9-beta: block 5, session acceptance 6 |
| --- | ---: | ---: |
| Donor structured, C1 / C8 all (tok/s) | 247.9 / 812.3 | 247.4 / 804.9 |
| Donor code, C1 / C8 all (tok/s) | 175.3 / 513.1 | 190.6 / 549.5 |
| Donor prose, C1 / C8 all (tok/s) | 121.0 / 394.1 | 129.5 / 425.1 |
| Fraser C1 at 1M (tok/s) / its first token (ms) | 174.1 / 1372 | 175.1 / 1525 |
| Fraser C4 at 1M, all (tok/s) | 407.0 | 423.1 |
| 4 x 128K decode at once, all (tok/s) | 252.2 | 292.5 |
| 1M decode, 1,024 tokens (tok/s) | 79.3 | 89.4 |

Block 7 with session acceptance 6 (the release candidate's default) gave structured C1 / C8 229.5 / 741.7 tok/s, code
203.8 / 579.1 tok/s and 4 x 128K decode 275.0 tok/s; block 5 with acceptance 0 left 4 x 128K decode at 245.7 tok/s.

v0.0.8-alpha's C8 varies between runs: in an earlier window of the same day it gave 304.4 tok/s, its first token in
14.3 s, against 394.9 tok/s and 5.6 s on a pre-release build of this release.

In R&D on 29 Nov 2026 (without prompt chunks), on the release candidate's draft set: v0.0.8-alpha with
`--draft_session_acceptance=6 --draft_block=7 --draft_positions=7` measured Fraser C1 177.7 tok/s and C4 439.0 tok/s in
one window (the release candidate's default C4 0.96x of that), and C1 183.3, C4 442.8, C6 453.1 tok/s in another
(`--focus=prefill`'s C6 439.2 tok/s 0.97x of that).

### Fixes
- **TP4_EXL3 with several users** (`--concurrency=multiple` at `--session_slots=8`) prefilled prompts that arrive
  together one at a time: since the axis tables of 9 Nov (every release since v0.0.3-alpha) its serve took
  `--prefill_order=2`, shortest remaining prompt first. On the 5-6 Nov donor decode (65,536-token sessions, 8 slots,
  structured prompts, one pass, the CMPs at 150 W) eight streams gave 774-776 tok/s in all against 869-875 tok/s on the
  6 Nov command, on every release executable alike. It now takes `--prefill_order=3`, shortest first with concurrent
  short tails, which keeps both the eight-stream rate and short prompts ahead of a long prefill. On the release
  candidate's executable with the order given (texts identical on every order):

  | `--prefill_order` (TP4_EXL3 `--concurrency=multiple`, 65,536 x 8) | Donor C8 structured, all (tok/s) | Three short Fraser prompts arriving 2, 6 and 10 s into a 52,905-token prefill: first token, median / worst (s) | The long prompt's first token (s) |
  | --- | ---: | ---: | ---: |
  | 0, round-robin chunks (the 6 Nov command's) | 869.4 | 11.55-11.57 / 15.45-15.56 | 20.7-20.8 |
  | 2, shortest remaining prompt (v0.0.3-alpha to the release candidate) | 774.4-776.4 | 1.81-1.86 / 1.93-1.98 | 22.3-22.4 |
  | 3, shortest with concurrent short tails (this release) | 868.4-869.7 | 1.82-1.88 / 1.94-2.00 | 22.1-22.4 |

  C1 stays 319-320 tok/s on every order. On the release's executable its `--concurrency=multiple` row gives C8 866.1
  tok/s (110.0 a stream, C1 318.2) and the short prompts their first token in 1.86-1.89 s (median; worst 1.96-2.08 s).
- **PP5's default draft.** The release candidate's default recipe ran draft block 7 with session acceptance 6: on the
  donor decode's structured prompts (65,536-token sessions, 8 slots) it gave C1 229.9 and C8 744.4 tok/s, against 248.3
  and 811.7 tok/s for v0.0.8-alpha's default in the same window. The default now drafts block 5 with session acceptance
  6, chosen by a draft A/B (Measured): structured C1 247.4 and C8 804.9 tok/s, with code, prose and the long outputs
  faster than v0.0.8-alpha's. The R5 layout, the schedule and the prompt chunks cost nothing on the donor decode.
- **Step graphs out of card memory.** A TP4_PRO or TP4_EXL3 serve with the default `--session_slots=max` no longer exits
  at startup when the step graphs find no card memory: such a card keeps the graphs it captured and runs its later
  segments without them (the same kernels, the same bits), and the serve starts. Startup prints each card's free memory
  before and after the graphs (`step graphs: card free MiB 0: A -> B ...`) and names a card whose graphs filled (`step
  graphs: full on card 0: ...`). The session fit still counts the sessions, not the graphs.
- **TP4_PRO's fit is bounded.** Its memory holds 2 sessions of 1M, but 2 x 1M tokens never served: v0.0.8-alpha exited
  at startup on its step graphs, and with them fixed the first request faults (see the Limits). Its fit now holds at
  most 6 sessions and 1.5M session tokens, the plans that served with every slot busy: `--session_slots=max` gives 1
  session at 1M, 3 at 512K, 6 at 256K and 6 at 128K and says so at startup (the fit line then names the bound in place
  of the advice of a shorter context); a count given above that is refused at startup, and so is a start whose card 0
  keeps under 1280 MiB free after the arenas, before any request.
- **An explicit `--draft_block` below an inserted depth.** Where an axis set inserts `--draft_positions=7`
  (`--category=code`), a `--draft_block` of 5 or 6 given with it was refused ("--draft_positions: above --draft_block"),
  as the parser took the inserted depth for the user's. An inserted depth now yields to the final block (5 or 6), as an
  omitted one does; a depth the user gives above the block is still refused.
- **A build with no model** (`make no_models`) refuses a command line with status 2, as every other command-line
  refusal, prints the refusal once and a usage it can give.
- **Model tables.** A model's refusal group with more rows than the cli's room is caught at compile time and refused at
  run time instead of switching its rules off; the registry check covers every member of the options table the cli
  calls; a serve of a model whose prompt format reads no tool calls is refused at parse; the pack-open refusal names the
  build's default model when no `--model` was given.
- **`make MODELS=...`** in a build folder that held another model list now rewrites the list (the model stamp), so `make
  clean` is no longer needed after a change of `MODELS`.
- **`make card_tests` passes as written.** It runs the trunk tests on each class-80 card alone with that card's PCI
  address (`--bus=`), runs the replay tests that have no fixture under compute-sanitizer too (they compare nothing and
  say so), and under compute-sanitizer the two backend tests no longer compare a closed card's free memory, which the
  tool keeps memory of its own on (its `--leak-check full` finds none of theirs left).

### For developers
- Generic engine code, its comments, strings and tests name no model: the model-words baseline is empty and `make lint`
  refuses any new one. The help and axis generators read the model's names from
  `tools/models/<model>/cli/generators.json`.
- Comments name what they mean in plain words, not internal plan or ruling labels.

### Upgrade from v0.0.8-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors and the storage profiles of v0.0.8-alpha are
unchanged, and its serve commands still parse, but a PP5 command now also takes the axis base's settings it does not
give: the R5 layout, the draft session acceptance, the pipeline schedule and, on serve,
`--prefill_prompt_chunks=1`. v0.0.8-alpha's recipe is its
original balanced command (the v0.0.8-alpha tag's SERVER_PROFILE_COMMANDS.json: L4, `--draft_block=5
--draft_positions=5`) with `--draft_session_acceptance=0 --pipeline_order=oldest --pipeline_arrival=queued
--prefill_prompt_chunks=0`. A TP4_EXL3
`--concurrency=multiple` serve now orders prompts with `--prefill_order=3`; `--prefill_order=2` gives v0.0.8-alpha's.

### Limits
- Beta software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The README's
  comparison tables give Anemone's columns as measured on 1 Dec 2026 with the documented balanced commands and the 5-6
  Nov protocols, the CMPs at 150 W (the 6 Nov runs set 180 W): TP4_EXL3 measures 5-7 % under its 6 Nov numbers, and at
  150 W the 6 Nov executable on its own commands gives the same Fraser and cold-nine numbers within 1 % in the same
  window and the same donor decode within 1 % as every later release (the matrix's V12); the peers keep their dates.
  Original exact's C1 decode keeps its 6 Nov measurement.
- PP5's R5 layout prefills the donor's 24-38K-token cold prompts 1-3 % slower than v0.0.8-alpha's L4 (3995-4031 against
  4117 tok/s on the release's executable, 65,536 x 8, 150 W): the trade for its 256K and 1M prefill (1.19x and 1.43x);
  `--focus=decode` keeps L4.
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim. Its
  default `--session_slots=max` at 1M (2 x 1M) is unmeasured, has no served bound and runs the same ring kernel as
  TP4_PRO: give `--session_slots=1` at 1M until v0.0.10.
- TP4_PRO serves at most 6 sessions and 1.5M session tokens in all, and refuses a start whose card 0 keeps under 1280
  MiB after the arenas. Its memory fits 2 sessions of 1M, 3 of 512K, 7 of 256K and 13 of 128K; the bound gives 1, 3, 6
  and 6. Card 0's free memory after the arenas, before the step graphs, at `--session_slots=max`:

  | TP4_PRO plan | Card 0 free (MiB) | Served |
  | --- | ---: | --- |
  | 1 x 1M | 3723 | served (Fraser C1, a 256K needle) |
  | 3 x 512K | 1891 | served, every slot busy |
  | 6 x 256K | 1535 | served, every slot busy |
  | 6 x 128K (the cap) | 3937 | served, every slot busy |
  | 12 x 128K (the token bound alone) | 819 | faulted on the first requests |
  | 7 x 256K (memory, unbounded) | 615 | faulted under 7 concurrent requests |
  | 2 x 1M (memory, unbounded) | 403 | faulted on the first request |
  | 6 x 256K beside 600 MiB of another program on every card | 634 | refused at startup (the floor) |

  Served means every slot busy at once (short Fraser streams in the lower slots and a needle of 90 % of the context in
  the highest, then Fraser at C = the slots); a fault is `CUDA_ERROR_LAUNCH_FAILED` on card 0 on the first request, and
  under compute-sanitizer (2 x 1M) a trap in the kernel `exact_ring`
  (`source/engine/library/rings/kernel_exact_ring.cu`) at the status check after the ring, block 0, threads 96 and up.
  The cause is not known yet, a debt for v0.0.10. TP4_EXL3 runs the same ring kernel in its BF16 modes and has neither
  the cap nor the floor: its low-headroom plans are unmeasured (see the 2.68 bpw map above).
- TP4_EXL3's default (a serve without axis flags) runs one session at a time (its THIN recipe): at the default 1M
  context only one session fits. Several sessions at a shorter context need `--concurrency=multiple` with
  `--session_slots=8` (its BATCH set applies at exactly 8 slots): on the 5-6 Nov donor decode at 65,536 x 8, eight
  structured streams gave 309.6 tok/s in all on the default (39.0 a stream, as one stream at a time) against 866.1 tok/s
  with `--concurrency=multiple` on the release's executable; one stream 313-320 tok/s either way. v0.0.8-alpha's default
  is the same (310.2 tok/s).
- First token: the default recipe's Fraser C1 first token is 0.90x of v0.0.8-alpha's (1533 against 1374 ms, the mean of
  its two runs) and its C4 first token 0.95x (4643 against 4434 ms), from the R5 layout and the schedule (every draft
  alike); `--focus=prefill`'s C1 first token is 0.91x, its C4 0.94x and its C6 0.99x; `--focus=decode` keeps L4's (C1
  1355 ms, C4 4190 ms). Retirement by mark is measured only with large side
  copies; `--side_copies=all` is not measured on the cards (its same-bits class is by design).
- Identity was checked on 2,664-token prompts with 2,048 generated tokens; the 256K, 4 x 128K and 1M outputs were
  checked by their needle answers only.
- Known gaps: 18 static-analysis findings, all known since v0.0.8-alpha, remain in 6 quality-check programs under
  `tests/check_cases/quality/`, a folder the analysis does not yet cover. The engine's CUDA-graph backend is card-tested
  only on the model's own kernel. `--original_head_offload` plans on the L4 layout alone.

### Known debts (for v0.0.10)
- TP4_EXL3 serves one session at a time unless `--concurrency=multiple` is given with exactly 8 slots (see the Limits):
  it should choose batching by itself when more than one session is configured.
- The draft block is fixed per recipe (5 by default, 7 an option): block 7 is faster on code and long outputs and
  slower on structured ones, so the block should adapt to the session's measured acceptance.
- TP4_PRO's fault when card 0 keeps under about 1 GiB after the arenas (see the Limits): its cause is not known yet; the
  cap and the floor keep a serve out of it.
- The served-count refusal (`refused: --session_slots: ...`) exits with status 1 and a second `the step "plan TP2 shards
  and state" failed` line; it should be refused at parse (the count and the context are known) with status 2.
- The four pipeline schedule knobs are accepted without a word where they are inert (the TP splits, pipeline depth 1,
  BATCH, `--tp_pipeline_overlap`); a startup line should say so.
- A side-copies mailbox that finds no card memory falls back to the card's stream, as documented, but the failed
  allocation also prints a CUDA failure line; the engine's failure line says "the server answers no more requests" under
  generate too.
- A side download into page-locked staging registers no reader of the block, so a teardown after a card's timeout with
  side copies on could reclaim a block a queued copy still writes.
- The index scan's card test runs no group of four rows of one session (the shared key tile); end-to-end identity covers
  it.
- After a pipeline failure, a card worker drains its card without waiting for a mirror-sync borrower of that card.
- Two benchmark-harness items of v0.0.8-alpha's hot-path proof stay open: a +5 ns reading per call of the answer
  reference in one probe (at most 0.94 parts per million of a token's time), and a probe whose plant does too little
  work to resolve below 0.5 ns per token.

### Release check
The release's executable was checked on the reference machine before the tag, on 30 Nov and 1 Dec 2026.
- **CPU:** every commit since v0.0.8-alpha built fresh in release, debug, thread and profile with the kernels (1,225
  programs and kernel modules each), with no diagnostic and every goal made (30 Nov), and so did the 1 Dec fix of the
  axis tables (1 Dec: 1,225 each, no diagnostic, the tree clean). At the release source, every part of `make check`
  passed: the lints, the header check (3 x 292), cppcheck and clang-tidy in the three hook combinations with nothing
  found, the layering, the no-model and second-model builds, every host suite in the four builds (728 runs; the axes
  test 540 rows and 2,041 cases in each), the python tests, the release audit and the self test. The check cases hold
  v0.0.8-alpha's 18 findings, all known since v0.0.8-alpha, and no new one. The release executable built fresh at the
  release source (SHA-256 prefix df0a13c1) is the one the Measured table and the identity, 1M-session and Fraser rows
  ran on; every other row names the build it ran on (VALIDATION.md compares them). Every documented serve command passes
  the parser (6 of 6).
- **Card tests:** every card test program, each run alone on the cards (the six one-card tests on each card in turn), on
  the release candidate before the fix round's changes (executable SHA-256 prefix ed620c5d): release, profile and debug
  60 of 60 each. Under compute-sanitizer (memcheck) over the profile build, 59 programs (the linear gate's test left
  out, as `make card_tests` leaves it), with 0 sanitizer errors; 7 official replay tests skip without their fixture in
  every mode (they compare nothing and say so), and the 2 backend tests' check that a closed card's memory is free again
  is skipped under compute-sanitizer, whose own memory on the card it would count (its `--leak-check full` finds 0 bytes
  of theirs left). At the release candidate's source, `make card_tests` as written passes for every card test the fix
  round changed: the two backend tests, and the two trunk tests on each class-80 card alone with its PCI address, in
  release, profile and debug; then under compute-sanitizer with the 7 replay tests, 0 sanitizer errors. The 1 Dec fix
  changes the axis tables' data alone, no kernel and no card test.
- **Identity:** three fixed-nonce Fraser T=0 requests at 524,288 tokens a session against v0.0.8-alpha's release
  executable: on the release executable, PP5's default recipe 3/3 (and the image chat golden request answers as
  v0.0.8-alpha did) and `--focus=prefill` 3/3; on the build before the base took session acceptance 6 (prefix acf28054,
  whose rows for these are the release's), `--focus=decode`, TP4_PRO and TP4_EXL3 (the 2.9 bpw map) 3/3 each, and
  TP4_EXL3 `--concurrency=multiple` at 65,536 x 8 (prefill order 3) 3/3 against v0.0.8-alpha's same serve. Identity was
  checked on 2,664-token prompts with 2,048 generated tokens; every donor decode text of the regression hunt and the
  draft A/B was the same as well.
- **TP sessions:** on the release candidate's executable (SHA-256 prefix bd0bd87e, whose TP4_PRO rows are the
  release's), TP4_PRO with `--session_slots=max` served 6 x 256K with every slot busy at once (Fraser T=0 streams of
  2,048 tokens in slots 0 to 4 and a 245,631-token needle in slot 5, its passphrase found; then Fraser at C6, 3
  batches), card 0 keeping 1535 MiB free after the arenas, with no failure line. 3 x 512K and 6 x 128K served the same
  way on the build before its last change (prefix bc765b5e), and beside 600 MiB of another program on every card that
  build refused its start at 6 x 256K before any request (`refused: card 0 keeps 634 MiB free after the arenas, below
  the 1280 MiB ...`). On the release candidate before the fix round (prefix ed620c5d), at 1M TP4_PRO starts 1 session
  and says why (`session slots: max: 2 of 1048576 tokens fit, this GPU split serves 1`), serves a 256K-token prompt (the
  needle found) and Fraser C1 3/3, and `--session_slots=2` at 1M is refused at startup. TP4_EXL3 (2.9 bpw) serves its
  one 1M session: a 256K-token prompt (the needle found, 3932 tok/s, on a pre-release build, prefix 0e5fe7b7) and Fraser
  C1 3/3.
- **1M sessions:** on a PP5 serve of the release executable (SHA-256 prefix df0a13c1) with `--session_slots=max`,
  `--context_tokens=1048576`, `--generated_tokens=1048576`, `--temperature=1` and `--top_p=1` (the requests at T=0), the
  startup fit admitted 6 session slots of 1,048,576 tokens each. Served: one fresh 1M-token session, the needle found,
  prefill 4336 tok/s (1,022,970 prompt tokens), decode 91.5 tok/s over 1,024 tokens; four at once, all 4 needles found,
  prefill 4383 tok/s in all (about 1096 tok/s each; 4,091,856 prompt tokens in 934 s), decode 266.8 tok/s in all.
- **Speed:** the table under Measured, on the release executable (SHA-256 prefix df0a13c1), v0.0.8-alpha's release
  executable (prefix b35b9768) run first and last.
- **Fraser:** the release executable (SHA-256 prefix df0a13c1) with `--context_tokens=524288` and
  `--generated_tokens=524288`, T=0, thinking off, 2,048 tokens, 1 user, 10 repetitions: median 176.8 tok/s, best 181.4
  tok/s; v0.0.8-alpha's release executable (prefix b35b9768) in the same lease: median 175.35 tok/s, best 179.1 tok/s;
  v0.0.9-beta runs at 1.01 times its speed (the release candidate, drafting block 7: 185.65 against 175.0).

## v0.0.8-alpha

Anemone v0.0.8-alpha completes the reorganisation of the code that separates the engine from the model. The engine reaches the model
only through tables: its geometry, checkpoint, plan, options, tensors, encoder and image processor live under
`source/models/deepseek_v41_flash/`, the build lists the models it carries, a run names the model it serves, and the engine
builds and runs its own tests with no model at all. The shipped program's hot paths were compared instruction by
instruction with v0.0.7-alpha's, and every difference is classified in the release's validation record.

### Changes
- **`--model=FOLDER`** chooses the model a run serves, by its folder name (default: the build's first model). A folder
  the build does not carry is refused at parse; a pack of another model the build carries is refused at its open,
  with one line naming both. The usage line and `help knobs` list it.
- **`help knobs`** prints the engine's rows, then the model's. The knob catalogue (`tools/cli/KNOBS.md`) gains an
  Owner column; the axis registry and its document are split the same way (`tools/cli/` for the engine,
  `tools/models/deepseek_v41_flash/cli/` for the model).
- **A build with no model.** `make no_models` builds the engine alone, in its own folder `build/no_models/`, and runs
  its host tests; such a build refuses a command line with "this build carries no model". A plain `make MODELS=` builds
  into `build/` and runs no test, and the build does not track a change of `MODELS` in a folder: run `make clean` after
  one.
- **More than one model.** A build carries the models `MODELS` lists. A model without a tail program plans none, so a
  model shaped differently from DeepSeek-V4.1-Flash gets only the programs it describes.
- The model's part of the user manual is `docs/models/deepseek_v41_flash/SERVING.md`.
- Every other resolver dry run, help, axis and usage text is as before; no exit status changes.

### Fixes
- **Tool calls at a stream's end.** When a tool-call block's closing head is decided only at the end of the stream (its
  tag's quote opened before its first `>` and never closed), the bytes after that `>` now reach the client as content
  after the calls, and the finish reason is unchanged. As in v0.0.7-alpha, the bytes after a malformed closing are
  still dropped when its tag's quote closes later in the stream or a later tag head decides it.
- **Anthropic Messages replay.** Text blocks anywhere among an assistant turn's tool_use blocks join the turn's text,
  in their order, ahead of its calls, as the Chat format carries the same answer.

### For developers
- `make lint` adds the layering and model-word checks: generic engine code names no model. `make check` adds the
  no-model build and a check that no model unit is compiled into a generic one.
- The tests that are the model's own live under `tests/models/deepseek_v41_flash/`; the generic tests run on the tests'
  own prompt format, tokenizer tables and function model. [docs/STYLE.md](docs/STYLE.md) and
  [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) describe the layout.

### Upgrade from v0.0.7-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.7-alpha are unchanged; `--model` may be left out.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.
- The tensor-parallel splits (`--placement=tp4_pro` and `--placement=tp4_exl3`) with the default `--session_slots=max`
  count only the session arenas, not the step graphs: on cards with room for a second 1M session (on TP4_EXL3, for
  example with the 2.68 bpw map) the step graphs can run out of memory and serve exits at startup with a device error,
  as in v0.0.7-alpha. Pass `--session_slots=1` until the next release counts them.
- Known gaps: 162 comments and strings in generic files, mostly engine help text, still name the model. They are
  listed, and `make lint` refuses any new one; they move to the model's side in the next release. 18 static-analysis
  findings remain in 6 quality-check programs under `tests/check_cases/quality/`, a folder the analysis does not yet
  cover. The engine's CUDA-graph backend is card-tested only on the model's own kernel.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
29 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version,
  2,048 (1,614 sweep, 90 text, 344 option scan) runs.
- **Card tests:** every card test program of the release tree, the tool-call parsing check and the image chat request
  on each split that serves images, each run alone on the cards: 62 of 62 passed.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched v0.0.7-alpha (source `440bba1`): PP5 15/15,
  TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3083 tok/s (1,022,969 prompt tokens in 331.8 s), decode 12.8 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 774 tok/s each (1320.0 to 1323.4 s), decode 241.4 tok/s in all (4.14 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 174.8 tok/s
  (5.72 ms/token), best 185.5 tok/s (5.39 ms/token).
  v0.0.7-alpha in the same window, with the CPU quiet: median 172.0 tok/s
  (5.81 ms/token); v0.0.8-alpha runs at 1.02 times its speed.

## v0.0.7-alpha

Anemone v0.0.7-alpha lets an Anthropic Messages client replay a turn that a token limit cut, and continues the
reorganisation: the largest source files are split into units by whole items, and the model's split policy, its
measured schedules and its help and usage texts move out of the cli. Every reorganisation step builds programs whose
hot paths are instruction-identical to the step before it in a one-partition build; the shipped build differs only
in classified link-time layout.

### Fixes
- **Anthropic Messages replay.** A turn cut at `max_tokens`, whose cut call went out as text after the whole calls,
  now replays verbatim: text blocks that end an assistant turn after its tool_use blocks join the turn's text, before
  its calls, as Chat carries the same answer. Its tool results are required as before; any other block after such
  text is refused as before.

### Reorganisation
- The scheduler (engine.c), the cli (commands.c) and the model's plan and program builder (model_v41.c,
  model_v41_program.c) are split into units by whole items, each with its leading comment, in its order; no logic is
  edited. The scheduler's stepping thread, its per-step functions and the engine's thread start are one unit.
- storage_autotune's stage table is a parameter the cli passes; the load and Engram stages stay apart.
- The model's split policy (which GPU splits it admits, with exact numerics and at which CMP order), its measured
  ladder and BATCH programs, its knob help paragraphs and its usage lines are the model's
  (`source/models/deepseek_v41_flash/options/`); the cli reads them, and every text is byte for byte as before.
- Each step was checked on x86-64 against the step before it: the hot functions instruction-identical (the split
  through a build with one link-time partition; the shipped build with only the classified link-time differences),
  the 238 kernel modules and both kernel tables byte-identical, the program dumps identical, the serve start identical
  (5,351,055 runs), and every resolver dry run, help, knob and usage text byte-identical.
- The remaining splits (P4b) and the move of the model's option state out of the cli (P5d2) follow in v0.0.8.

### Upgrade from v0.0.6-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.6-alpha are unchanged.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
22 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version
  (1,614 runs). The Messages replay: the adapter's 13 neighbouring suites in the four builds and its contract test in
  release and debug, the cut turn's verbatim replay included; against v0.0.6-alpha's reader, 2,000,000 generated
  requests in each of release and debug, 0 differences: each read alike or, where v0.0.6-alpha refused the text
  after a tool_use, as v0.0.6-alpha reads the same turn with its text first.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched v0.0.6-alpha (source `5047a71`): PP5 15/15,
  TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3074 tok/s (1,022,969 prompt tokens in 332.7 s), decode 12.9 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 766 tok/s each (1333.3 to 1336.7 s), decode 237.2 tok/s in all (4.22 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 171.4 tok/s
  (5.83 ms/token), best 181.0 tok/s (5.52 ms/token).
  v0.0.6-alpha in the same window, with the CPU quiet: median 170.8 tok/s
  (5.85 ms/token); v0.0.7-alpha runs at 1.00 times its speed.

## v0.0.6-alpha

Anemone v0.0.6-alpha makes the DSML tool-call parser tolerant, so that a tool call the model writes in any spelling
of DSML reaches the client as a tool call, and reorganises the source into module folders, with the model's code
under its own folder and prefix. Every reorganisation step builds the same programs as the step before it.

### Fixes
- **DSML tool calls (DSML-1).** The parser read only the exact reference bytes, so a call written with other spacing,
  an ASCII `|`, another keyword case or attribute order, or without a closing tag, or not after the blank line the
  reference writes before the block (for example straight after the reasoning), came back to the client as text. It
  now reads one grammar for chat completions, Anthropic messages and Responses: any whitespace inside a marker (at
  most 16 at each place of a head), `｜` or `|`, the keywords in any case, attributes in any order and quoting,
  closings implied by the next marker or the end. A closing tag written without its `<` is read as the closing
  (counted). A block opened by the reference's exact head is read by v0.0.5-alpha's rule first. A tool name is
  matched against the request's declared tools, exactly first, then ignoring case and `-`/`_`, never by its prefix; a
  name with no match goes out as parsed, so the client's unknown-tool error lets the model try again. At a token
  limit, a call that was cut off goes out as text, never as an executable call (counted cut_at_limit). Each repair is
  counted in `anemone_dsml_repairs_total`. Generation, sampling and every token are unchanged.
  `--dsml_parsing=reference` keeps v0.0.5-alpha's parser byte for byte. Speculative decoding was ruled out as a
  cause: with it on and off, production's settings give byte-identical output at T=0 and T=1 (254 turns).

### Reorganisation
- `source/`, `include/anemone/`, `generated/` and `tests/` are in module folders, and the model's tools and docs in
  `tools/models/` and `docs/models/`. Host files, headers and generated tables are named for what they hold; the
  model's kernel modules and test programs take its `ds41f_` prefix (two generic modules are renamed as well:
  `kernel_tp2_join` is `kernel_tp_join`, `kernel_head_offload` is `kernel_peer_row_copy`); the model's macros,
  enumerators, types and functions take its prefix; dead definitions are deleted; the renamed files are formatted
  with the Linux clang-format.
- Each step was checked on x86-64 against the step before it: the release programs, the 238 kernel modules and both
  kernel tables byte-identical (the module renames through a build with the renames put back, the prefix rename after
  the symbols are stripped), and the program dumps identical.
- The serve start prepares its programs, image programs and the head's banks through functions a test can call; the
  behaviour is unchanged (5,351,055 serve-start runs identical). `ds41f_split_program_dump_test` also covers the
  prefill caps (44 cases, 844 programs).

### Upgrade from v0.0.5-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.5-alpha are unchanged. Source paths, test program names and the model's kernel module names have
changed: a script that builds or names them must follow the new paths.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.
- Anthropic Messages: replaying a turn whose cut-off call went out as text after a tool_use returns 400 (the
  adapter's existing rule); replay the tool_use blocks only.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
21 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version
  and the help and usage text that names `--dsml_parsing`. DSML-1: the 525 variant cases in every build and 10,000
  fuzz cases in release and debug, 0 failures; `--dsml_parsing=reference` byte-identical to v0.0.5-alpha's parser on
  all of them (1,323,984 runs).
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched v0.0.5-alpha (source `d208e01`): PP5 15/15,
  TP4_PRO 15/15, TP4_EXL3 15/15; and v0.0.4-alpha (source `6ecf1bb`): PP5
  15/15, TP4_PRO 15/15, TP4_EXL3 15/15.
- **Tool calls:** on PP5 with production's serve options, 12 tool-loop scenarios, thinking off and on. At T=0 their
  24 first turns were identical with speculative decoding on and off, and under
  `--dsml_parsing=reference` identical to v0.0.5-alpha's; the tolerant parser's turns equalled the reference's on all
  24 it did not repair. At T=1, 72 tool loops in each of the three runs (tolerant
  and reference with speculative decoding, tolerant without) ran to their end with no request refused, and no DSML
  marker reached the text without a counted repair.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3062 tok/s (1,022,969 prompt tokens in 334.1 s), decode 12.9 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 765 tok/s each (1335.2 to 1338.6 s), decode 239.8 tok/s in all (4.17 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 172.8 tok/s
  (5.79 ms/token), best 183.0 tok/s (5.46 ms/token).
  v0.0.5-alpha in the same window, with the CPU quiet: median 171.9 tok/s; v0.0.6-alpha runs
  at 1.00 times its speed.

## v0.0.5-alpha

Anemone v0.0.5-alpha corrects v0.0.4-alpha's two out-of-date help texts and one TP4_EXL3 argument refusal, adds a
program dump that later source changes are checked against, and publishes golden scores for all 435 cases.

### Fixes
- **The help texts of v0.0.4-alpha's known issues.** `anemone help axes`, `tools/cli/AXES.md`, `tools/cli/KNOBS.md`
  and `tools/cli/axes.json` give PP5's `--concurrency=multiple` row the 6 sessions at 1M that v0.0.4-alpha measured
  on 17 Nov 2026 (they said v0.0.3-alpha's 5), and USAGE's section 9.3 dates its counts. `anemone help knobs
  points_per_run` and KNOBS.md give `--points_per_run`'s load-stage range as 0..78: its 35 arms twice, then its
  eight-point confirmation (they said 0..39).
- **An explicit `--tp_head_shards=0` on TP4_EXL3 runs.** The base inserts head and draft shards 1, and the parser
  refused the composed arguments (`--tp_draft_shards: needs --tp_head_shards=1`). The axes now bound the draft shards
  by the head shards and the draft layers by the draft shards, so the inserted values follow the explicit one. Only
  argument sets the parser refused before change.
- `model_v41_placement_test`'s verdict names the card over its budget, its weights and the bytes above, in every build
  (the release build compiles the engine's own error line out).
- `exl3_descriptor_test` also covers an established descriptor beside a pack the model lists as established.
- Comments and docs name what review and request labels stood for, or give their dates.

### Reorganisation, first part
- `tools/measure/request_front_end.mk` links again: its source list names `chat_images.c`.
- The serve start chooses its programs and describes its cards through functions a test can call; the behaviour is
  unchanged. Over 12,441,600 option sets the programs chosen are the earlier source's in every one.
- `model_v41_split_program_dump_test` dumps the programs each GPU split prepares (41 cases, 784 programs), so that two
  source versions can be shown to prepare the same programs.

### Quality
- **Golden scores for all 435 cases** (66,409 positions), captured with `anemone capture` on the three GPU splits'
  default routes at R = 6, R = 1 beside it: NLL 0.0867 on PP5, 0.0867 on TP4_PRO and 0.1178 on TP4_EXL3 with the 2.9
  bpw map, against the golden's own 0.0742; top-1 agreement 98.01 %, 98.01 % and 96.20 %
  ([GOLDEN_METRICS.md](docs/models/deepseek_v41_flash/results/GOLDEN_METRICS.md)). The 2.68 bpw map's numbers are recorded only.

### Upgrade from v0.0.4-alpha
Replace the executable. The model data, the EXL3 maps and their descriptors, the storage profiles and the serve
commands of v0.0.4-alpha are unchanged.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map serves only on `--exl3_unrated_map=1`; its golden numbers are recorded, not a quality claim.
- At 256K, PP5's 17th session leaves the first card about 7.7 MiB of its budget: a little less free memory there at
  startup gives 16.

### Release check
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was checked on the reference machine before the tag, on
19 Nov 2026.
- **CPU:** the full build in release, debug, thread and profile; the lints, cppcheck, clang-tidy and `make analysis`
  clean; every host suite in the four builds, the header check, the python tests and the release audit; the release
  objects equal the previous build's but for the two version texts; every resolver dry run equal but for the version.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3 (the 2.9 bpw map), one user and 15 streams a route, with each serve's
  given copies kept (`--turbo_load=0`), its outputs matched the previous build (source `73082c9`): PP5
  15/15, TP4_PRO 15/15, TP4_EXL3 15/15; and v0.0.4-alpha (source
  `6ecf1bb`): PP5 15/15, TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3089 tok/s (1,022,969 prompt tokens in 331.1 s), decode 12.7 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 767 tok/s each (1332.1 to 1335.5 s), decode 241.5 tok/s in all (4.14 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 171.5 tok/s
  (5.83 ms/token), best 183.7 tok/s (5.44 ms/token).

## v0.0.4-alpha

Anemone v0.0.4-alpha is a C11/CUDA engine for DeepSeek-V4.1-Flash-1017, on four CMP 170HX cards for EXL3, and on four
CMP 170HX plus an RTX PRO 6000 Blackwell for the original weights. It adds an Engram autotune stage, an engine-native
teacher-forced logits capture, EXL3 map descriptors with quality statuses and card numbering by PCI address, and PP5
fits one more 1M session.

### Serving
- **One more 1M session on PP5.** A PP plan sizes its attention-core scratch by a slab and its queries by a span, as
  its programs use them, which leaves 226.25 MiB more for sessions on every PP card; the programs and their outputs
  are unchanged. The release gate's PP5 serve fitted 6 sessions of 1,048,576 tokens (v0.0.3-alpha: 5).
  The engine's placement test at the same free memory gives 6 / 10 / 17 / 24 sessions at 1M / 512K / 256K / 128K
  (v0.0.3-alpha: 5 / 10 / 16 / 22). TP plans are unchanged.
- **Cards numbered by PCI address.** The CUDA backend numbers the visible cards by PCI domain, bus and device, whatever
  `CUDA_DEVICE_ORDER` or the order of a `CUDA_VISIBLE_DEVICES` list says, and prints one line when that differs from
  the driver's order ([INSTALL.md](INSTALL.md#card-placement)). `CUDA_DEVICE_ORDER=PCI_BUS_ID` is no longer needed
  for the PP5 fit.
- **A command-line refusal that was silent names the option and why,** in one `refused: OPTION: WHY` line before the
  usage. The refusals that already gave their reason keep their own wording, and some of them name no option.
- An inserted `--pipeline_steps` yields to an explicit `--batch_rows` (BATCH runs one pipeline step), and the
  `axes from` line says so.

### Loading and storage
- **The Engram autotune stage.** `anemone autotune PACK --stage=engram --tokens=FILE...` tunes serving's Engram step
  I/O (threads per copy, spin and pin: 32 arms) by replaying real token traces at seven levels, with cold reads and a
  byte-identity check of every point against the per-row path, and confirms the best challenger against the default
  with an A D D A. It writes the profile's own `engram` section, which serving applies (knob over profile over default)
  with a tagged `engram step io:` line; its parameters and state are separate from the load stage's. The earlier
  combined tuning is retired: `anemone autotune PACK` without `--stage` runs the copy, load and Engram stages in turn
  ([STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md)).
- **Turbo load beside given copies.** Serve runs the replica search beside copies given on the command line too, not
  only beside a lone source. Before, one extra copy path turned the search off: on 15 Nov 2026, with the same binary,
  PP5 given the tables, the pack and one copy read 2 copies in 29.63 s, while the search from the tables and the pack
  alone read 4 in 16.94 s. A load given more than one copy prints one `turbo load: the load reads N copies:` line, and
  `--turbo_load=0` keeps exactly the given copies. A replica on a drive that holds a given copy is refused
  (`duplicate_physical_device`), and a given copy on no described drive (an anonymous `st_dev`, or a medium that names
  no drive: overlay, a loop or virtual block device, FUSE, a network filesystem) ends the search with one
  `unknown_physical_topology` line naming it; a copy on tmpfs or ramfs shares no drive.
- **The load stage in a balanced order.** Its 35 arms run in a fixed balanced order and then reversed, so a linear
  drift cancels in each arm's mean, with a warm-up before the first point, an eight-point A D D A D A A D confirmation
  and, before each point, a wait for every NVMe drive to cool below 60 °C (at most 180 s).
  `tools/measure/load_arena_probe` measures the stage's host read point by point.
- A stale replica receipt that the search passes over is named on a `storage: replica receipt` line.
- `anemone autotune` copes with an unset `HOME`: with neither `XDG_CONFIG_HOME` nor `HOME` it refuses by name for want
  of a default profile.

### EXL3
- **Map descriptors with quality statuses.** At startup the engine reads an EXL3 map's descriptor and checks it against
  the open pack, the model and the tables. The established 2.9 bpw map serves by default: `tools/model_data.sh`
  writes its descriptor with the quality `established`. A map of quality `none`, such as the 2.68 bpw map, serves only
  with `--exl3_unrated_map=1`. The descriptor's SHA-256 goes on the startup line.
- `--exl3_map=NAME` picks `NAME.exl3map` in `--model_dir`'s folder (default `model`).
- One table, `EXL3_WIDTHS`, drives every width set and kernel instantiation; every CUDA module is byte-identical.
- The engine carries a registry of its models (one entry, DeepSeek-V4.1-Flash): an EXL3 pack naming a model the build
  does not carry is refused in one line, and with `--exl3_tc_moe=1` the routed experts are checked against the
  tensor-core MoE's geometry before anything loads.

### Quality and code
- **`anemone capture`,** the engine-native teacher-forced logits capture: each golden case runs generate's whole path
  as a forced continuation, one or several rows a step as decode's verify steps run, and each drawing step's full F32
  head rows are read where the sampler read them, checked against their witness and written in the scorer's layout.
  `tools/golden/golden_capture_score.py` scores a capture against the
  [golden dataset](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden). The default path is unchanged.
- **REUSE compliance:** `reuse lint` passes on the tree. Every file states its copyright and licence, in its own
  header or through `REUSE.toml`, and every licence text is in `LICENSES/`. The Linux kernel's `.clang-format` keeps
  its header verbatim and is declared GPL-2.0-only.
- The [option catalogue](tools/cli/KNOBS.md) covers the `anemone autotune` and `anemone capture` options.
- `startup_axes_test` keeps its Engram store under `TMPDIR`, so it passes from any working directory, and the host
  tests free what they hold on their no-kernel paths.
- **Proven changes:** every merge had CPU proof on the reference machine: every program built in release, debug,
  thread and profile with GCC 14.2 (native and cross), the host suites under the sanitizers, mutants of the changed
  checks, object identity outside the intended changes and the dry-run sweep identical except its named texts, plus an
  adversarial review of the code. The [release gate](#release-gate)'s identity check compares the release with
  v0.0.3-alpha (source `f57d813`) on the three GPU splits' gated routes (PP5, TP4_PRO and TP4_EXL3; one user, 15
  streams each).

### Upgrade from v0.0.3-alpha
- **An EXL3 map made by v0.0.3-alpha's `tools/model_data.sh`** has a descriptor of quality `none` beside it, which
  v0.0.4-alpha refuses without `--exl3_unrated_map=1`. Rewrite the descriptor with the converter as v0.0.4-alpha's
  `tools/model_data.sh` calls it. The converter never writes over a map or a descriptor, so it writes into a new
  folder; the map it makes there is the same bytes as yours, and its descriptor then goes beside your map. `DATA` is
  the data folder your map is in, by the absolute path it was made with (the `tools/model_data.sh` destination),
  `EXL3` the EXL3 source folder, `NEW` a folder that does not exist yet and `PYTHON` the model-data environment's
  Python ([MODEL_DATA.md](docs/models/deepseek_v41_flash/MODEL_DATA.md)). From the v0.0.4-alpha repository root:

  ```sh
  mkdir "$NEW"
  "$PYTHON" tools/convert/make_virtual_pack.py --native "$DATA/original.anemone" --hybrid "$DATA/hybrid" \
    --exl3-config "$EXL3/quantization_config.json" \
    --quality-established "LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw @ 0be63c33, TP4_EXL3's default map: qualified by the release gates' TP4_EXL3 identity checks (RELEASE_NOTES.md) and its golden metrics (docs/results/GOLDEN_METRICS.md)" \
    --output "$NEW/model.exl3map"
  cmp "$NEW/model.exl3map" "$DATA/model.exl3map" &&
    mv "$DATA/model.exl3map.descriptor.json" "$DATA/model.exl3map.descriptor.json.v0.0.3-alpha" &&
    mv "$NEW/model.exl3map.descriptor.json" "$DATA/model.exl3map.descriptor.json"
  ```

  The converter only reads `DATA` and `EXL3` (the routed experts again: about 2 minutes on the reference machine) and
  writes only into `NEW`. If `cmp` reports a difference, the map was not made from these paths: nothing is moved, and
  v0.0.4-alpha's `tools/model_data.sh` makes the map again. The engine reads only `model.exl3map.descriptor.json`, so
  it ignores the kept v0.0.3-alpha descriptor, and startup prints `exl3 descriptor: ... quality established (...)`.
  `NEW` can then be removed.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- The 2.68 bpw EXL3 map has no quality claim yet; it serves only on `--exl3_unrated_map=1`.
- At 256K, PP5's 17th session leaves the first card about 7.7 MiB of its budget: a little less free memory there at
  startup gives 16.
- Golden scores for all 435 cases, with `anemone capture`, follow in a later release.

### Known issues
Two help texts built into the executable are out of date; the next release corrects them:
- `anemone help axes` gives PP5's `--concurrency=multiple` row "5 at 1M", v0.0.3-alpha's count, and so do
  `tools/cli/AXES.md`, `tools/cli/KNOBS.md` and `tools/cli/axes.json`. On v0.0.4-alpha PP5 fits
  6 sessions at 1M ([USAGE.md](docs/USAGE.md)).
- `anemone help knobs points_per_run` and `tools/cli/KNOBS.md` give `--points_per_run`'s load-stage range as 0..39
  ("the load stage's grid of 35, then its A D D A's 4"). The load stage takes 0..78: its 35 arms run twice (70
  points), then its eight-point A D D A D A A D confirmation. The Engram stage's 0..72 is right.

### Release gate
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was gated on the reference machine before the tag, on
17 Nov 2026.
- **Cards:** `backend_cuda_card_test` passed in debug and release under `CUDA_DEVICE_ORDER` unset, `FASTEST_FIRST` and
  `PCI_BUS_ID`, and the EXL3 rotation, EXL3 TCP forms and top-k card tests passed. The plain PP5 serve fitted the same
  sessions under the three orders, and the 2.68 bpw map was refused without `--exl3_unrated_map=1` and served with it.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3, one user and 15 streams a route, with each serve's given copies kept
  (`--turbo_load=0`), its outputs matched v0.0.3-alpha (source `f57d813`): PP5 15/15, TP4_PRO
  15/15, TP4_EXL3 15/15; and the earlier production build (source `84858e7`): PP5
  15/15, TP4_PRO 15/15, TP4_EXL3 15/15. On PP5 with the replica search
  beside the same given copies (the default, no `--turbo_load=0`), its outputs matched v0.0.3-alpha's with the copies
  kept: 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 6 session slots of
  1,048,576 tokens each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3076 tok/s (1,022,969 prompt tokens in 332.6 s), decode 12.8 ms/token; four at once,
  HTTP 200 for all 8 requests, all 4 needles found, prefill about 766 tok/s each (1333.4 to 1336.8 s), decode 238.8 tok/s in all (4.19 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 171.1 tok/s
  (5.84 ms/token), best 182.0 tok/s (5.49 ms/token).

## v0.0.3-alpha

Anemone v0.0.3-alpha is a C11/CUDA engine for DeepSeek-V4.1-Flash-1017, on four CMP 170HX cards for EXL3, and on four
CMP 170HX plus an RTX PRO 6000 Blackwell for the original weights. The [README](README.md) has the overview, the
1M-session table and the first-time setup.

### Serving
- **1M tokens for every session.** `--context_tokens` defaults to 1,048,576 and `--session_slots` to `max`: the
  startup fit serves as many full-context sessions as the cards hold, and is never shrunk automatically.
- **GPU split plus four axes.** `--placement` (PP5, TP4_PRO, TP4_EXL3) picks the split. `--category`, `--exactness`,
  `--concurrency` and `--focus` each carry a measured knob set per split. `--weights` and `--model_dir` name the weight
  family and the model folder.
- **Opt-in Anthropic `POST /v1/messages`**, with thinking controls and the same `/metrics` accounting as chat
  completions.
- **Opt-in Prometheus `/metrics`**, matching vLLM V1's metric names.

### Loading and storage
- **Turbo load.** Verified replicas on every local NVMe drive are found by their receipts and read in parallel with
  O_DIRECT and io_uring. The TP host arena steals work between copies. `anemone replicate --adopt` admits an existing
  copy after a full digest check.
- **Turbo Engram.** The Engram tables stay in RAM when they fit. Otherwise `auto` keeps the largest share that does and
  reads the rest from NVMe a step at a time on io_uring threads per copy, every block verified and a stalled read
  retried on another copy. The decision and its budget are printed at startup.
- **`anemone autotune` in stages.** `--stage=copy` prepares and verifies the replicas (24 workers by default);
  `--stage=load` tunes the TP host load into a profile section, enabled by `--qualify`.
- **New load defaults** ([STORAGE_PROFILE.md](docs/user/STORAGE_PROFILE.md)):
  - `anemone autotune --copy_hash_pairs=1` hashes the copy's source two chunks at a time, with the same digests:
    96 GiB to one target copied at 4.93 and 5.02 GB/s against 4.84 and 5.00 with one hash a chunk. `=0` is the
    earlier default.
  - The PP loader reads each copy with 4 readers (`--reader_threads_per_copy=4`, from 2): real PP5 serve loads took
    16.442 and 16.399 s against 16.854 and 17.207 s with 2, +3.58 % beyond a 2.07 % spread
    ([USAGE.md](docs/USAGE.md#knob-reader_threads_per_copy)).
  - `--load_piece_mib` stays 16 MiB on PP and TP: 64 MiB was no faster on PP5 loads, and TP4_PRO's tuned candidate
    loaded 1.54 % slower than the defaults ([KNOBS.md](tools/cli/KNOBS.md)).

### EXL3
- EXL3 widths K2, K2.5, K3 and K4, read per matrix from the pack. The 2.68 bpw map fits 2 sessions of 1M on TP4_EXL3;
  it is opt-in, with no quality claim yet.
- The EXL3 expert kernels are also built for the RTX PRO 6000.
- The converter admits a checkpoint by validation and writes a descriptor beside each map, with its provenance and a
  quality status.

### Quality and code
- **All linters clean, with no exceptions:** on a clean checkout `make analysis` (cppcheck at the exhaustive level,
  clang-tidy with every warning an error) exits 0, and the layout, literal and MUST_CHECK lints report nothing. There
  is no suppression and no list of accepted findings: the last named ones were fixed in code (the libFuzzer entry
  points are asm labels, a test counts allocations with its own allocator).
- **Lint cleanup, behaviour-neutral:** the source is rewrapped to 120 columns, the cppcheck and clang-tidy findings
  are fixed in code and padded structs are reordered. Every cleanup commit kept its objects identical, or its outputs
  identical on the three GPU splits' gated routes (PP5, TP4_PRO and TP4_EXL3; one user, 15 streams each).
- **`source/commands.c`:** the program's code moved out of `source/main.c` into `source/commands.c` and
  `source/commands.h`, a unit linked into the program and every test like any other source file. `main.c` keeps only
  `main()`, and no test includes it. This is the first slice of the source reorganisation.
- **Golden reference:**
  [anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)
  holds 435 cases and 66,409 positions, with the full F32 heads and a compact top-64 reference.
  `tools/golden_score.py --compact` scores NLL, perplexity, top-1 and top-k agreement and certain-token agreement
  against it.
- **Proven changes:** the lint and cleanup merges kept objects or outputs identical; every merge ran under
  sanitizers with an adversarial review; the default and feature changes are in their own sections above. The
  [release gate](#release-gate-1)'s identity check compares the release with the last GPU-gated build (source
  `288fa1e`) on the three GPU splits' gated routes (PP5, TP4_PRO and TP4_EXL3; one user, 15 streams each).
- [CONTRIBUTING.md](CONTRIBUTING.md) sets the bar for pull requests and issues.

### Limits
- Alpha software. The exact profile stays bounded to one session of 512 tokens. Vision is experimental. The comparison
  tables in the README keep their 6 November measurements, within the v0.0.2-alpha [measured scope](#measured-scope).
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` is required: without it the RTX PRO 6000 can be enumerated first and the PP5 startup
  fit fails with a message that does not name the cause ([INSTALL.md](INSTALL.md#card-placement)). The engine does
  not yet order the cards by itself.
- `make host_tests` needs `HOME` set: under `env -i` without it, a case of `replica_prepare_test` fails, so
  [BUILD.md](BUILD.md)'s command gives it an empty folder.

### Release gate
The release executable ([VALIDATION.md](docs/VALIDATION.md)) was gated on the reference machine before the tag.
- **Identity:** on PP5, TP4_PRO and TP4_EXL3, one user and 15 streams a route, its outputs matched the last gated build
  before the release commit (source `288fa1e`): PP5 15/15, TP4_PRO 15/15, TP4_EXL3 15/15; and the earlier production
  build (source `84858e7`): PP5 15/15, TP4_PRO 15/15, TP4_EXL3 15/15.
- **1M sessions:** on a PP5 serve with `--session_slots=max`, `--context_tokens=1048576`, `--generated_tokens=1048576`,
  `--temperature=1` and `--top_p=1` (the requests at T=0), the startup fit admitted 5 session slots of 1,048,576 tokens
  each. Served: one fresh 1M-token session, HTTP 200, the needle found, prefill 3087 tok/s (1,022,969 prompt tokens in
  331.3 s), decode 12.9 ms/token; four at once, HTTP 200 for all 8 requests, all 4 needles found, prefill about 766
  tok/s each (1333.5 to 1336.9 s), decode 238.1 tok/s in all (4.20 ms/token).
- **Fraser:** the same serve with `--context_tokens=524288` and `--generated_tokens=524288`, T=0, thinking off, 2,048
  tokens, 1 user, 10 repetitions: median 173.2 tok/s (5.78 ms/token), best 179.4 tok/s (5.57 ms/token).

## v0.0.2-alpha

Anemone provides a C11/CUDA DeepSeek-V4.1-Flash-1017 engine targeting four CMP
170HX cards for EXL3, and four CMP 170HX cards plus an RTX PRO 6000 Blackwell
for original weights. See [README](README.md), [BUILD](BUILD.md),
[INSTALL](INSTALL.md), [model preparation](docs/models/deepseek_v41_flash/MODEL_DATA.md) and
[the complete server recipes](docs/models/deepseek_v41_flash/SERVER_PROFILES.md).

This public layout keeps the full comparison matrix, concise benchmark methods,
source-review notes and curated machine-readable results. Internal handoffs,
development diaries, raw workstation receipts and duplicate historical documents
are archived separately. Complete build/generator source is included; executable
Python tools use explicit `.py` filenames, and build outputs are not shipped.
This snapshot contains no Git metadata or history.

Licensing metadata, version/startup attribution and five corrected help entries
preserve the existing inference defaults and CUDA payloads. All serve options
are documented. The Pi template uses the requested model display name and endpoint/
key placeholders, with private user-list creation and Linux getrandom guidance.
Required author attribution and the original license terms remain intact.

### Measured scope

The [full matrix](docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md) retains all dated comparisons
and source/binary identities. Current non-golden coverage is 42 attempts from an
86-job catalogue: 40 passes, one TP4 mixed identity failure and one unqualified
capacity cleanup attempt, with 44 jobs unattempted. Both failed/unqualified rates
are withheld. The separate prompt-chunk guard and PP5 mixed tests pass 96/96.

Six Curtis jobs, four functional snapshot jobs, two actual 100K-class pilots and
two Fraser reasoning jobs pass their bounded protocols. The 100K prompts contain
99,972 native input tokens plus one output, with two fresh repetitions per
balanced format. Q timings with CPU overlap are not performance results.
Fraser's short diagnostics and one-token restoration do not establish full
quality or logical-state equivalence. Exact is one session and 512 total tokens;
original balanced output depends on native PRO layer placement.

Current full golden replay remains 0/435 cases per balanced format, and actual
Pi remains unrun. Historical 54-case conditional-head scores keep their date
and denominator. Needles, soak, seeded isolation, other unexecuted protocols,
fixture gates and unsupported capabilities remain explicit. Source reviews are
not GPU tests. No extra HumanEval/GSM8K acquisition or evaluation is included.

The public-package companion manifest records actual source-only build checks,
archive identities and executable hashes; [VALIDATION.md](docs/VALIDATION.md)
explains their scope. No inference optimization or new GPU benchmark is implied
by this repository cleanup.
