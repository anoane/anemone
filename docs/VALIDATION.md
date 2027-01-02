<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Validation and evidence boundaries

## v0.0.28.1-beta

### Published build, 2 January 2027

- Build with `make release` for `znver4`. The executable has SHA-256 `a8ae9435788b7437c30a0ccf8109f9a703ee6ad9f4405d48f1b1436f4a654259`.
  `make lint`, `make header_check`, `make check_generated`, `make release_audit`, the static analysis and the Python suite passed.
  The host suites passed 258 programs each, in release and in a debug build with address and undefined-behavior sanitizers.
- On the cards, 32 starts with the files on one, two or three NVMe drives, five of them with v0.0.28-beta for comparison, one for each of TP4_FITQ2 with the 2.60 map, TP4_FITQ2 with
  the 3.25 map, PP5, PP5_FITQ2 and TP4_EXL3. The copies were made with `anemone replicas create` and removed again with `anemone replicas delete`. Each start answered a short prompt,
  one of 8,000 tokens and one of 60,000 at temperature 0. All answers of a preset were the same, also between the two versions.
  The README has the [start times](../README.md#first-time-setup-replicas-and-autotune), here are the [server commands](BENCHMARK_COMMANDS.md#starts-with-copies-made-by-anemone-replicas).

### Copies of a model, 2 January 2027

With the cards hidden, the debug host tests used a small real-layout pack and a private mount table.
The command tests covered creation, completion, verification, plans, deletion, source aliases and
removal, adopted links, locks and an open reader without a lock. They interrupted publication, trimming
and deletion with SIGKILL and injected space and sync errors. They checked refusals with a substituted
symlink, a corrupt byte and a part receipt claiming the wrong part. The load tests tried all nine ordered
pairs of whole, weights-only and tables-only copies beside the source, rejecting any missing-range read.
The FITQ 2.0 fixture checked copying, discovery, verification and removal with an absent shard.

The release and debug host suites each passed 258 programs. The debug build used address and
undefined-behavior sanitizers. After the last planning change, nine storage tests passed again under
the sanitizers. The new test counts the missing ranges on a copy with a separate metadata block.
The two-drive native test passed with a 3 percent floor in its private fixture. Lint, standalone
header compilation, generated-file checks, clang-tidy and cppcheck passed. The release audit
checked 348 executables and 163 kernel modules. The Python suite passed
with two optional client tests skipped because their SDK was absent.

On a private copy, the released v0.0.28-beta reported `finalized_replica_unverified` for a tables-only
pack in `autotune --stage=copy`. The updated command reported `part_copy_skipped`. Both left it intact.

The new automatic search was compared with `--turbo_load=0` on checkpoint 1214. The source pack and
2.60 bpw map shared an 8 TB NVMe drive. A 2 TB NVMe drive held a whole copy. TP4_FITQ2 used four
CMP 170HX cards and PP5 also used the RTX PRO 6000. Each cell below is one fresh server start in
seconds to `/health`, with 1,048,576 context tokens, temperature 0, prefix reuse off and storage profiles
off. Each configuration also ran a separate teacher-forced capture. Both 129,280-value F32 rows
matched byte for byte within each comparison, as did the chat reply, stop reason and completion count.

| Extra copies found | Placement | Discovery off (s) | Discovery on (s) |
| --- | --- | ---: | ---: |
| Whole pack on 2 TB | TP4_FITQ2 | 48.093 | 37.900 |
| Whole pack on 2 TB | PP5 | 49.304 | 33.101 |
| Whole pack on 2 TB and tables on 4 TB | TP4_FITQ2 | 48.835 | 35.212 |
| Whole pack on 2 TB and tables on 4 TB | PP5 | 48.809 | 31.783 |
| Whole packs on 2 and 4 TB | TP4_FITQ2 | 48.085 | 34.615 |
| Whole packs on 2 and 4 TB | PP5 | 48.809 | 26.448 |
| Whole pack on 2 TB and weights on 4 TB | TP4_FITQ2 | 48.085 | 36.426 |
| Whole pack on 2 TB and weights on 4 TB | PP5 | 48.809 | 28.114 |
| Whole pack on 2 TB and FITQ 2.0 map on 4 TB | TP4_FITQ2 | 47.706 | 32.338 |

The whole and weights-only trials shared one baseline per placement. Between them, the command
removed the n-gram ranges from the 4 TB copy. The remaining weights passed a separate verification.

With both copies present the released beta ignored the tables-only file. Its TP4_FITQ2 start took
47.504 seconds. Setting `--engram_ram_percent=0` on the new build opened three table sources.
That start took 40.443 seconds. The disk reader answered 1,056 requests with zero deadline misses.
Both runs matched the same in-memory baseline, including both logit rows.

Fresh copies from the 8 TB NVMe drive to the 4 TB NVMe drive used eight workers, no rate cap and
a 3 percent free-space floor on the destination. Each started with an empty target and included readback
and verification. These were separate runs. The weights measurement overlapped the release audit.

| Part | Bytes copied | Seconds |
| --- | ---: | ---: |
| `engrams` | 209,726,844,928 | 149.466 |
| `weights` | 307,536,994,304 | 249.199 |
| FITQ 2.0 map (`weights`) | 181,408,509,732 | 304.547 |

A separate `replicas verify` of the copied manifest and shards passed in 186.727 seconds.
The capture checked all 45 copied shards against the manifest in 15.9 seconds. The timed server
start reused that check. Both load locations reported zero failed reads.

The two pack parts share 5,398,528 bytes of header and index. Completing the tables-only file copied
307,531,595,776 bytes. The plan now counts actual held ranges even if the filesystem charges extra
blocks for metadata. After removing the tables, verifying the remaining weights took 26.530 seconds.

A separate resumable tables-only create used `--seconds=35 --rate_mib=1536 --copy_workers=4`. Four runs exited
75 and the fifth exited 0. Together they wrote and checked 209,726,844,928 bytes. A separate verify
took 17.972 seconds. A combined plan left 113,483,345,920 bytes after completing the pack and
correctly refused the 181,408,509,732-byte map on the same drive.

## v0.0.28-beta

### Published build, 1 January 2027

Built on 1 January 2027 and tested on 1 and 2 January. The changes concern reads of the n-gram tables
from NVMe and the load and Engram sections of the storage profile.

- Build with `make release` for `znver4`. The executable has SHA-256 `7842c432ff3b29b0638603d74ab297eda7b8001c3f5e0596efb51f871d87fe11`.
  `make header_check`, `make check_generated` and `make release_audit` passed.
- On four CMP 170HX cards and, for PP5, the RTX PRO 6000, with contexts of 1,048,576 tokens, temperature 0
  and prefix reuse off. The maps are 2.60 bpw except where marked. The plain PP5 start uses original weights.
  The text and token counts of each answer were compared with v0.0.27-beta with the tables in RAM on
  the same placement. The tables below include only runs whose replies matched byte for byte.
- First token in ms (tok/s) of one cold prompt, three visits a length unless marked. The client asks
  for 12 tokens, and for 400 on the separate writing test. Each row gives the median of one start.
  With the tables in RAM the order was old, new, new, old. Row owners means `--prefill_row_owners=1`.

  | Placement | 8,000 | 60,000 | 120,000 | Writing, tok/s |
  | --- | ---: | ---: | ---: | ---: |
  | TP4_FITQ2, row owners, all in RAM, v0.0.27-beta | 1,734 (4,613) | 6,666 (9,001) | 12,794 (9,379) | 184.36 |
  | TP4_FITQ2, row owners, all in RAM | 1,744 (4,588) | 6,696 (8,961) | 12,845 (9,342) | 183.89 |
  | TP4_FITQ2, row owners, all in RAM, second visit | 1,743 (4,590) | 6,677 (8,985) | 12,843 (9,344) | 183.73 |
  | TP4_FITQ2, row owners, all in RAM, v0.0.27-beta, second visit | 1,749 (4,575) | 6,688 (8,971) | 12,848 (9,340) | 183.82 |
  | TP4_FITQ2, row owners, 14% in RAM, one drive | 2,002 (3,997) | 6,955 (8,627) | 13,091 (9,166) | 177.48 |
  | TP4_FITQ2, row owners, 14% in RAM, one drive, v0.0.27-beta | 2,270 (3,525) | 9,125 (6,575) | 17,678 (6,788) | 177.23 |
  | TP4_FITQ2, row owners, none in RAM, one drive | 2,043 (3,915) | 6,942 (8,643) | 13,139 (9,133) | 177.19 |
  | TP4_FITQ2, row owners, none in RAM, two drives | 1,922 (4,163) | 6,821 (8,796) | 12,947 (9,268) | 176.63 |
  | TP4_FITQ2, row owners, 14% in RAM, two drives | 1,916 (4,175) | 6,783 (8,845) | 12,927 (9,283) | 176.50 |
  | TP4_FITQ2, row owners, none in RAM, three drives | 1,893 (4,226) | 6,790 (8,837) | 12,904 (9,300) | 176.80 |
  | TP4_FITQ2, row owners, 50% in RAM, one drive | 1,928 (4,148) | 6,812 (8,807) | 12,982 (9,244) | 179.62 |
  | TP4_FITQ2, row owners, none in RAM, one drive, Linux AIO | 2,060 (3,884) | 6,951 (8,632) | 13,142 (9,131) | 177.16 |
  | TP4_FITQ2, row owners, 14% in RAM, one drive, Linux AIO | 2,048 (3,907) | 6,938 (8,648) | 13,130 (9,140) | 177.30 |
  | TP4_FITQ2, row owners, 14% in RAM, two drives, profile | 1,919 (4,168) | 6,773 (8,859) | 12,935 (9,277) | 176.35 |
  | TP4_FITQ2, all in RAM, v0.0.27-beta | 1,886 (4,242) | 9,449 (6,350) | 18,519 (6,480) | 184.29 |
  | TP4_FITQ2, all in RAM | 1,885 (4,243) | 9,483 (6,327) | 18,537 (6,473) | 184.06 |
  | TP4_FITQ2, all in RAM, second visit | 1,887 (4,240) | 9,487 (6,324) | 18,536 (6,474) | 184.09 |
  | TP4_FITQ2, all in RAM, v0.0.27-beta, second visit | 1,889 (4,235) | 9,479 (6,330) | 18,545 (6,471) | 183.71 |
  | TP4_FITQ2, 14% in RAM, one drive | 2,497 (3,204) | 13,701 (4,379) | 26,977 (4,448) | 178.80 |
  | TP4_FITQ2, row owners, 14% in RAM, one drive, profile | 1,997 (4,007) | 6,918 (8,673) | 13,101 (9,160) | 177.26 |
  | PP5, all in RAM, v0.0.27-beta | 2,070 (3,866) | 10,230 (5,865) | 20,083 (5,975) | 125.46 |
  | PP5, all in RAM | 2,088 (3,832) | 10,296 (5,828) | 20,150 (5,955) | 125.39 |
  | PP5, all in RAM, second visit | 2,090 (3,828) | 10,305 (5,822) | 20,172 (5,949) | 125.25 |
  | PP5, all in RAM, v0.0.27-beta, second visit | 2,093 (3,822) | 10,308 (5,821) | 20,174 (5,948) | 125.21 |
  | PP5, none in RAM, one drive | 2,230 (3,588) | 10,386 (5,777) | 20,244 (5,928) | 121.05 |
  | PP5, 14% in RAM, one drive | 2,216 (3,610) | 10,406 (5,766) | 20,314 (5,907) | 121.07 |
  | PP5, none in RAM, two drives | 2,160 (3,704) | 10,349 (5,798) | 20,189 (5,944) | 121.61 |
  | PP5_FITQ2, all in RAM, v0.0.27-beta | 1,793 (4,461) | 10,029 (5,982) | 20,145 (5,957) | 124.03 |
  | PP5_FITQ2, all in RAM | 1,798 (4,448) | 10,099 (5,941) | 20,180 (5,946) | 124.13 |
  | PP5_FITQ2, all in RAM, second visit | 1,798 (4,450) | 10,120 (5,929) | 20,186 (5,945) | 124.17 |
  | PP5_FITQ2, all in RAM, v0.0.27-beta, second visit | 1,797 (4,453) | 10,112 (5,934) | 20,188 (5,944) | 124.04 |
  | PP5_FITQ2, 14% in RAM, one drive | 1,956 (4,089) | 10,273 (5,841) | 20,273 (5,919) | 119.67 |

- Four writers beside one 60,000-token prompt. The longest gap is between successive pieces of text
  received by one client. The last column counts gaps that overlap the wait for the first token.
  TP uses five elastic slots for these runs. With row owners the startup log names the return to
  ordinary chunks because the larger chunks need four slots. Every writer produced text during the wait.

  | Placement | First token of 60,000 | Longest gap, ms | During the prompt, ms |
  | --- | ---: | ---: | ---: |
  | PP5, all in RAM, v0.0.27-beta | 19,741 (3,039) | 60.5 | 60.5 |
  | PP5, all in RAM | 19,881 (3,018) | 60.0 | 60.0 |
  | PP5, none in RAM, one drive | 19,320 (3,106) | 67.1 | 67.1 |
  | PP5, 14% in RAM, one drive | 19,544 (3,070) | 68.8 | 68.8 |
  | PP5, none in RAM, two drives | 19,752 (3,038) | 64.8 | 64.8 |
  | PP5, 14% in RAM, one drive, four writers, v0.0.27-beta | 19,144 (3,134) | 66.4 | 66.4 |
  | PP5, none in RAM, one drive, four writers, v0.0.27-beta | 19,053 (3,149) | 66.2 | 66.2 |
  | PP5_FITQ2, all in RAM, v0.0.27-beta | 19,702 (3,045) | 58.5 | 58.5 |
  | PP5_FITQ2, all in RAM | 19,773 (3,034) | 59.6 | 59.6 |
  | PP5_FITQ2, 14% in RAM, one drive | 19,699 (3,046) | 61.1 | 61.1 |
  | PP5_FITQ2, 14% in RAM, one drive, four writers, v0.0.27-beta | 19,526 (3,073) | 60.2 | 60.2 |
  | PP5, 14% in RAM, one drive, four writers, v0.0.27-beta, second visit | 18,974 (3,162) | 66.9 | 66.9 |
  | TP4_FITQ2, row owners, all in RAM, four writers, v0.0.27-beta | 15,965 (3,758) | 369.8 | 369.8 |
  | TP4_FITQ2, row owners, all in RAM, four writers | 15,959 (3,760) | 371.3 | 371.3 |
  | TP4_FITQ2, row owners, 14% in RAM, one drive, four writers, v0.0.27-beta | 22,227 (2,699) | 455.8 | 455.8 |
  | TP4_FITQ2, row owners, 14% in RAM, one drive, four writers | 20,433 (2,936) | 440.2 | 440.2 |
  | TP4_FITQ2, all in RAM, four writers, v0.0.27-beta | 15,922 (3,768) | 369.9 | 369.9 |
  | TP4_FITQ2, all in RAM, four writers | 15,988 (3,753) | 378.4 | 378.4 |
  | TP4_FITQ2, 14% in RAM, one drive, four writers, v0.0.27-beta | 22,201 (2,703) | 466.2 | 466.2 |
  | TP4_FITQ2, 14% in RAM, one drive, four writers | 22,218 (2,701) | 457.9 | 457.9 |
  | PP5, 14% in RAM, one drive, four writers | 19,026 (3,154) | 70.4 | 70.4 |
  | PP5, none in RAM, one drive, four writers | 19,008 (3,156) | 70.7 | 70.7 |
  | PP5_FITQ2, 14% in RAM, one drive, four writers | 19,170 (3,130) | 59.4 | 59.4 |
  | TP4_FITQ2, all in RAM, four writers, second visit | 15,942 (3,764) | 371.1 | 371.1 |
  | TP4_FITQ2, all in RAM, four writers, v0.0.27-beta, second visit | 16,025 (3,744) | 378.1 | 378.1 |
  | PP5, none in RAM, one drive, four writers, v0.0.27-beta, second visit | 18,641 (3,219) | 95.8 | 95.8 |

  The longest gap grew in some comparisons. For example, on PP5 with 14% in memory, starting
  the writers just after the warm-up gave 70.37 ms against 66.89 ms with v0.0.27-beta.
  No read missed its deadline in either run.

- A first repeat with 14% in RAM, three starts a version and four rounds a start, gave a mean longest gap of 69.85 ms against
  67.43 ms with v0.0.27-beta, and over rounds that met its rule for a slowdown (p = 0.014). So few starts cannot tell a version from a start.
- We then repeated the PP5 comparison with more starts, the same warm-up and four writers beside a 60,000-token
  prompt. Each start ran three rounds. We counted a gap on any of the four streams if the gap
  overlapped the wait for first text. We averaged each statistic over the three rounds and then
  over starts. The table gives gaps in ms and prompt times in ms (tok/s). All replies matched
  the earlier in-memory reference byte for byte. All starts kept six sessions of 1,048,576 tokens.
  We reused the [PP5 commands](BENCHMARK_COMMANDS.md#v0028-beta) with fresh ports.
  The rebuilt v0.0.27-beta executable had the same SHA-256 as the installed copy.

  | In RAM | Version | Starts | Longest | 99% | 99.9% | Mean | First token of 60,000 |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 14% | v0.0.27-beta | 9 | 67.919 | 55.717 | 63.273 | 19.172 | 19,212 (3,123) |
  | 14% | v0.0.27-beta rebuilt | 9 | 67.966 | 55.976 | 63.381 | 19.201 | 19,256 (3,116) |
  | 14% | v0.0.28-beta | 9 | 67.887 | 55.922 | 63.479 | 19.223 | 19,274 (3,113) |
  | 100% | v0.0.27-beta | 6 | 59.953 | 52.186 | 56.518 | 18.653 | 19,745 (3,039) |
  | 100% | v0.0.28-beta | 6 | 59.292 | 52.226 | 56.427 | 18.665 | 19,744 (3,039) |

  We counted a slowdown if either the longest gap or the 99th percentile had a higher mean
  with p < 0.05. We set the rule before the repeat. Each exact one-sided permutation test
  reassigned whole starts between two builds. The table gives p against the installed
  v0.0.27-beta.

  | In RAM | Comparison | Longest | 99% |
  | --- | --- | ---: | ---: |
  | 14% | v0.0.27-beta rebuilt | 0.4713 | 0.0727 |
  | 14% | v0.0.28-beta | 0.5223 | 0.1272 |
  | 100% | v0.0.28-beta | 0.7673 | 0.4221 |

  Neither setting met the rule for a slowdown. With 14% in RAM and one drive, the change in
  each measure was smaller than the difference between the two runs of the same v0.0.27-beta
  executable. The three builds had the same mean position in the order. The installed copy
  went first in three of the four groups of starts. We kept every start.

- From launching the server to the first piece of text of an eight-token prompt, 2.60 map with row owners.
  The one-drive order was default, profile, profile, default. The other rows have one start per entry.
  The folders keep their defaults and name the mismatch with the pack's profile.

  | Start, seconds | Default | With profile |
  | --- | ---: | ---: |
  | Pack, one drive | 48.53 and 48.51 | 48.16 and 47.90 |
  | Pack, two drives | 48.03 | 47.62 |
  | Folders | 48.22 | 48.52 |

- Autotune measured 78 load points on one drive and 78 on two. The load stage chose no reader cap
  and 8 MiB on one drive, with a 7.49% margin and 27.22% spread. On two it kept the default 16 MiB.
  The Engram stage measured 32 settings each of io_uring and Linux native AIO and four comparison points
  per run. Its built-in sample selected four unpinned io_uring threads per copy and a 200 µs spin.
  The geometric mean cost across the eight levels fell from 9.925 to 4.389 ms on one drive and from 5.856 to 3.152 ms on two.
  A separate prompt of 7,996 ids selected 50 µs on one drive, with a spread of 20.77%.
  The copy stage wrote and verified all 517,258,440,704 bytes. Resume after an interrupt, qualification,
  stale profiles and the run without `--stage` were checked.
- Host tests passed in release, profile, thread-checker, debug with the address and undefined-behaviour
  checkers and plain debug, 257 programs each, and 176 without models. Three replica fixtures and the
  storage manager tests used a private scratch directory name.
- The other parts of `make check` passed, including lint, cppcheck, clang-tidy, layering, Python tests,
  the second model and the self-test of the GPU checks. Python skipped the external conformance vectors,
  a separate replica fixture and two checks that need the official client library.
- Later on 2 January, with the same program: 23 starts with the files on one, two or three drives. The kinds of copies were a whole pack, a map folder and a file with the
  n-gram tables alone, made with the commands in the [README](../README.md#first-time-setup-replicas-and-autotune) and compared with their source byte for byte. Each start answered a short prompt, one of
  8,000 tokens and one of 60,000. All answers of a preset were the same. The README has the start times.
  [Server commands](BENCHMARK_COMMANDS.md#starts-with-copies-on-several-drives).
- These tests did not run `make card_tests`, compare rows of logits or repeat the quality sets.
  [Server commands](BENCHMARK_COMMANDS.md#v0028-beta).

## v0.0.27-beta

Built and tested on 1 January 2027. The changes concern prompts on TP4_FITQ2; the other placements run the code of v0.0.26-beta.

- Build: `make release` with GCC 14.2.0 for `znver4`, all warnings as errors, from an empty build folder. The executable, the same from two build folders, has SHA256
  `fdd7d76cab7ee4c137b211f1e53ac73ed42d3021ecb5a58536d5d3593a9cf424`. `make header_check`, `make check_generated` and `make release_audit` passed.
- Logits and texts, four CMP cards at 150 W, contexts of 1M, chunks of 2,048 rows, temperature 0: v0.0.26-beta's executable
  (`a98d3d76…`), this one, and this one with `--prefill_row_owners=1` on the 2.60 map with four sessions; the first two on the 3.25 map with its one session.
  Both programs were linked with an added routine that writes each drawn row of logits to a file.
  - 24 written prompts of 40 to 60,000 tokens, among them four that arrive together: 396 rows a start, 1,188 compared. Every byte is
    the same, and so are the texts. Planted faults (the first and the last bit, a short row, a wrong text, a wrong count) were found.
  - 50 pieces of source code, five each of ten lengths from 40 to 60,000 tokens: 300 rows a start, 900 compared. Every byte and every text is the same.
  - With the switch every prompt above 6,381 tokens used the larger chunks, 21 in the first set and 75 in the second.
  - 2.60 map, prefix reuse on: six conversations of three turns on four sessions, four prompts with a shared beginning, four prompts of 60,000 tokens whose client leaves after 0.35 to 3.1 s and which are then sent again,
    and ten prompts two or three at a time, some beside a session that writes: 39 requests and 856 rows a start, the same texts and bytes in all three starts. 102 of the rows are also the same as those of the prompt alone.
- First token of one cold prompt, the client and texts of v0.0.24-beta's and v0.0.26-beta's tables, two starts with three prompts a length, mean of the two
  medians, in ms (tok/s). `+ fronts` is `--prefill_row_owners=1`:

  | Prompt tokens, ms (tok/s) | 2.60 map | 2.60 map + fronts | 2.60 map with the PRO | 3.25 map | 3.25 map with the PRO |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 40 | 43 (926) | 43 (932) | 43 (931) | 43 (933) | 78 (516) |
  | 500 | 267 (1,876) | 270 (1,853) | 266 (1,881) | 288 (1,738) | 335 (1,492) |
  | 1,000 | 461 (2,171) | 467 (2,143) | 460 (2,175) | 498 (2,009) | 532 (1,879) |
  | 2,000 | 692 (2,889) | 704 (2,842) | 681 (2,937) | 712 (2,808) | 732 (2,733) |
  | 2,700 | 972 (2,778) | 1,074 (2,514) | 964 (2,801) | 997 (2,708) | 1,088 (2,482) |
  | 4,000 | 1,353 (2,955) | 1,374 (2,910) | 1,335 (2,997) | 1,401 (2,855) | 1,383 (2,893) |
  | 8,000 | 1,886 (4,242) | 1,732 (4,618) | 1,866 (4,286) | 1,990 (4,021) | 1,949 (4,104) |
  | 16,000 | 3,033 (5,275) | 2,429 (6,587) | 2,877 (5,561) | 3,182 (5,029) | 3,020 (5,298) |
  | 32,000 | 5,447 (5,875) | 3,944 (8,113) | 4,982 (6,423) | 5,688 (5,626) | 5,305 (6,032) |
  | 60,000 | 9,496 (6,319) | 6,478 (9,262) | 8,440 (7,109) | 9,894 (6,064) | 9,073 (6,613) |

  | Prompt tokens, ms (tok/s), fast | 2.60 map | 2.60 map with the PRO | 3.25 map | 3.25 map with the PRO |
  | --- | ---: | ---: | ---: | ---: |
  | 40 | 55 (726) | 55 (729) | 78 (515) | 77 (517) |
  | 500 | 213 (2,351) | 213 (2,350) | 335 (1,492) | 334 (1,499) |
  | 1,000 | 464 (2,156) | 297 (3,367) | 521 (1,918) | 523 (1,914) |
  | 2,000 | 662 (3,021) | 463 (4,320) | 701 (2,853) | 702 (2,850) |
  | 2,700 | 694 (3,892) | 618 (4,372) | 1,068 (2,529) | 1,069 (2,525) |
  | 4,000 | 867 (4,615) | 674 (5,938) | 1,363 (2,936) | 1,337 (2,991) |
  | 8,000 | 1,383 (5,785) | 1,033 (7,745) | 1,887 (4,239) | 1,805 (4,431) |
  | 16,000 | 2,372 (6,744) | 1,894 (8,447) | 2,949 (5,426) | 2,644 (6,051) |
  | 32,000 | 4,370 (7,323) | 3,294 (9,715) | 5,207 (6,145) | 4,477 (7,147) |
  | 60,000 | 7,918 (7,578) | 5,888 (10,191) | 8,948 (6,705) | 7,437 (8,067) |

- The same against v0.0.26-beta in one session of measurements, other texts, two starts with three visits a length, in the order old, new, switch, switch, new, old (3.25 map: old, new, new, old):

  | Prompt tokens, ms (tok/s) | 2.60 map, v0.0.26-beta | 2.60 map, now | now + fronts | 3.25 map, v0.0.26-beta | 3.25 map, now |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 40 | 53 (750) | 43 (936) | 43 (940) | 77 (516) | 43 (937) |
  | 100 | 120 (833) | 110 (910) | 110 (908) | 146 (685) | 111 (897) |
  | 200 | 205 (977) | 144 (1,386) | 206 (971) | 205 (974) | 146 (1,373) |
  | 300 | 298 (1,007) | 203 (1,479) | 283 (1,061) | 327 (916) | 202 (1,483) |
  | 400 | 314 (1,276) | 225 (1,777) | 314 (1,275) | 324 (1,234) | 230 (1,740) |
  | 500 | 279 (1,790) | 254 (1,970) | 256 (1,951) | 325 (1,541) | 271 (1,843) |
  | 700 | 549 (1,275) | 446 (1,569) | 536 (1,306) | 602 (1,162) | 461 (1,517) |
  | 1,000 | 472 (2,117) | 431 (2,320) | 438 (2,283) | 507 (1,971) | 468 (2,138) |
  | 2,000 | 671 (2,981) | 653 (3,061) | 660 (3,032) | 690 (2,899) | 667 (3,000) |
  | 2,700 | 1,035 (2,608) | 941 (2,870) | 1,035 (2,608) | 1,056 (2,557) | 955 (2,826) |
  | 4,000 | 1,315 (3,043) | 1,309 (3,055) | 1,322 (3,027) | 1,347 (2,969) | 1,343 (2,978) |
  | 8,000 | 1,815 (4,408) | 1,784 (4,483) | 1,653 (4,841) | 1,891 (4,230) | 1,877 (4,263) |
  | 8,192 | 1,798 (4,557) | 1,767 (4,637) | 1,632 (5,018) | 1,868 (4,386) | 1,860 (4,404) |
  | 10,477 | 2,171 (4,827) | 2,130 (4,918) | 2,009 (5,216) | 2,229 (4,700) | 2,218 (4,723) |
  | 12,288 | 2,379 (5,164) | 2,344 (5,243) | 2,077 (5,916) | 2,462 (4,991) | 2,446 (5,024) |
  | 16,000 | 2,918 (5,484) | 2,878 (5,559) | 2,335 (6,853) | 2,999 (5,335) | 2,981 (5,368) |
  | 16,384 | 2,952 (5,551) | 2,919 (5,613) | 2,371 (6,911) | 3,034 (5,401) | 3,023 (5,420) |
  | 32,000 | 5,248 (6,098) | 5,192 (6,163) | 3,780 (8,465) | 5,361 (5,969) | 5,337 (5,995) |
  | 60,000 | 9,126 (6,574) | 9,045 (6,633) | 6,221 (9,645) | 9,286 (6,461) | 9,245 (6,490) |

- One session that writes 64 tokens after a prompt of 192 tokens, tokens a second: 2.60 map 366.5 with v0.0.26-beta, 365.3 now, 364.4 with the switch; 3.25 map 353.7 and 353.0.
- Four prompts of 208 to 256 tokens that arrive within a millisecond, 64 tokens each, 2.60 map: mean first token after 867 ms with v0.0.26-beta, 829 now, 871 with the switch; all four answers complete
  after 1,314, 1,339 and 1,312 ms; longest wait for a token 32, 81 and 32 ms. On the 3.25 map, which has one session, they wait for each other: mean first token 919 ms and 688 now,
  all complete after 1,789 and 1,422 ms.
- Free memory of a card after the step graphs, in MiB: 2.60 map 1,301, 1,205, 1,325 and 1,205 with v0.0.26-beta, 1,075, 979, 1,101 and 979 now, 1,219, 1,119, 1,239 and 1,119 with the switch; 3.25 map 773, 719, 797 and 719 with v0.0.26-beta, 455, 401, 477 and 401 now. As many sessions fit as before, four and one.
- Host tests: all 257 programs in the release, profile, thread-checker and debug builds, the debug build with the address and undefined-behaviour checkers. All passed.
- The rest of `make check`: the lints, the Python tests (without the cases that need a pack on a second disk or the official client library), cppcheck and
  clang-tidy with no finding, the build without models, the second model's build and the self-test of the GPU checks.
- Not run: `make card_tests`, the quality sets with their references (equal logits make them those of v0.0.26-beta), 250 W, several users' tables (MIA, Fraser) and
  prompts with images on the new steps, which do not use them.
- The server command of every start is in [BENCHMARK_COMMANDS.md](BENCHMARK_COMMANDS.md#v0027-beta).

## v0.0.26-beta

Built and tested on 31 December 2026 and 1 January 2027. The change is one step of a prompt on TP4_FITQ2; no kernel source differs from
v0.0.25-beta's.

- Build: `make release` with GCC 14.2.0 for `znver4`, all warnings as errors. The executable, the same from two source trees, has SHA256
  `a98d3d76ad8a6e2f2043e2763607b4ccd617993c6a13f3e7b30e24940651948b`. `make header_check` and `make release_audit` passed.
- Logits, four CMP cards at 150 W, this executable with the new default and with `--tp_split_least_rows=512`, one session, chunks of 2,048 rows, each file's
  SHA256 compared: 28 long prompts, 54 others and the 54 short ones, with the 2.60 and with the 3.25 map: 136 of 136 and
  136 of 136 equal. Only 16 of these prompts have a step of 448 rows, so 32 more were made for it, 16 lengths from 40 to 4,600 tokens with 24
  positions each; 24 of them have the step. With the 2.60 map (development build of the same change) and with the 3.25 map every
  logit byte is equal, a repeated run equals itself, and one planted bit was found.
- First token of one cold prompt, the client and texts of v0.0.24-beta's tables, two starts with three prompts a length, mean of the two medians, in ms (tok/s).
  "With the PRO" does not use the new step:

  | Prompt tokens, ms (tok/s) | 2.60 map | 2.60 map with the PRO | 3.25 map | 3.25 map with the PRO |
  | --- | ---: | ---: | ---: | ---: |
  | 40 | 55 (729) | 55 (726) | 78 (515) | 78 (515) |
  | 500 | 293 (1,707) | 373 (1,339) | 338 (1,479) | 413 (1,209) |
  | 1,000 | 496 (2,017) | 578 (1,729) | 535 (1,868) | 612 (1,634) |
  | 2,000 | 709 (2,821) | 796 (2,511) | 737 (2,715) | 814 (2,456) |
  | 2,700 | 1,060 (2,548) | 1,067 (2,529) | 1,088 (2,481) | 1,090 (2,478) |
  | 4,000 | 1,362 (2,937) | 1,349 (2,966) | 1,403 (2,850) | 1,390 (2,878) |
  | 8,000 | 1,905 (4,200) | 1,982 (4,036) | 2,001 (3,998) | 2,034 (3,934) |
  | 16,000 | 3,072 (5,208) | 2,993 (5,346) | 3,198 (5,003) | 3,104 (5,154) |
  | 32,000 | 5,520 (5,797) | 5,113 (6,259) | 5,713 (5,602) | 5,396 (5,930) |
  | 60,000 | 9,621 (6,236) | 8,592 (6,983) | 9,945 (6,033) | 9,154 (6,555) |

- Writing, 2.60 map, the same program with 512 and with 448, started in the order 512, 448, 448, 512: one story 148.6 and 149.8 tok/s with 512, 151.9 and
  151.5 with 448; four together 356.8 and 353.9, 355.9 and 355.6. Three writers beside prompts of 2,000 tokens: 183.5 and 182.6, 190.0 and 192.0 together;
  the prompt's first token 1,149 ms (1,753 tok/s) and 1,156 ms (1,741 tok/s), 1,015 ms (1,985 tok/s) and 1,011 ms (1,993 tok/s); the
  longest wait of a writer 304 to 309 ms, 300 to 304 ms. Beside prompts of 500 tokens all are level. The writers' texts are the same.
- Host tests: all 255 programs in the debug build with the address and undefined-behaviour checkers. The programs that hold the changed code
  ran in the thread-checker, profile and release builds too (`ds41f_tp_fitq2_program_test`, `ds41f_axes_test`, `ds41f_option_bits_test`,
  `ds41f_plan_test`, `ds41f_placement_test`; `ds41f_tp_session_fit_test` in the profile and release builds), with three cases of `ds41f_split_program_dump_test` in each
  (`tp4_fitq2_split_tail`, `tp4_fitq2_multiple`, `tp4_fitq2_1m`). All passed.
- The rest of `make check`: the lints, the Python tests (without the cases that need a pack on a second disk or the official client library), cppcheck and clang-tidy with no finding, the build without models, the second model's build
  and the self-test of the GPU checks.
- Not run: the other host tests in the thread-checker, profile and release builds, the stability runs, and `make card_tests`.
- The server command of every start here is the one of [BENCHMARK_COMMANDS.md](BENCHMARK_COMMANDS.md) for `tp4_fitq2` and `tp4_fitq2_pro` with the map
  in question; with 512 it has `--tp_split_least_rows=512` besides.

## v0.0.25-beta

Built and tested on 31 December 2026. The speed was compared with v0.0.24-beta's on two placements; the version has no
row of its own in the tables.

- GPU code: no kernel source differs from v0.0.24-beta's.
- Build: `make release` with GCC 14.2.0 for `znver4`, all warnings as errors. The executable, the same from a clean
  source tree, has SHA256 `2d56fa29c3bf62d090fbcf88403ed835f05a630d9cfeed1650d34d6d5ba4ef2e`. `make header_check` and
  `make release_audit` (the GPU modules of the release) passed, as did the layout, literal, layering and option-table
  checks.
- On the cards, CMP cards at 150 W, contexts of 1M, beside the v0.0.24-beta executable: the six answers of a fixed set
  (short, story, code, a reasoning effort, tools, a prompt of 10,633 tokens) at temperature 0 are the same on PP5, on
  TP4_FITQ2 with the 2.60 map and on TP4_FITQ2 with the 3.25 map and `--concurrency=balanced`. Without that option
  the 3.25 map takes other settings, and answers can differ ([release notes](../RELEASE_NOTES.md)).
- PP4_FITQ2 with the 2.60 map and `--engram_ram_percent=60`: three starts one after another, serving after 50, 48 and
  47 s, with the same answers. The hang reported in issue #3 did not appear.
- Model names, on PP5 with three aliases, one of them not ASCII and one the model's own name: Chat, Responses, Messages
  (whole and streamed) and the render under each name, four names outside the list, seven faulty lists, the statistics
  and the metrics: 41 checks.
- `GET /load` read 0, 3 and 0 before, during and after three streams. The render gave as many tokens as each served
  prompt had, one with a JSON schema included, and twenty renders of 10,633 tokens paused an open stream for at most
  91 ms. An unknown format, a schema with a faulty keyword and a temperature of 9 were refused by the render with the
  chat's own answer. `HEAD` got 405 or 404 without a body, `get /load` 405.
- PP5 started with `--driver_call_limit_seconds=1` in 50 s; no call of the card driver took that long.
- Other processors: the `x86-64-v3` build, made in a folder that held a `znver4` build, compiled every C file again and
  no GPU module, and gave the same six answers on PP5. On the Zen 4 host the start check built for Zen 5, Sapphire
  Rapids and Granite Rapids refused and named the missing sets; built for Zen 4, `x86-64`, its `v3` and `v4` and
  `native` it went on. The check's machine code holds no instruction beyond `x86-64`. Eighteen cases of changed, empty,
  unknown and faulty settings of make behaved as [BUILD.md](../BUILD.md#processors-other-than-zen-4) says.
- Speed beside v0.0.24-beta, both programs started twice in turn, one table each; the first and second start.
  PP5: story 117.5 and 117.3 tok/s before, 117.4 and 117.2 now; code 258.6 and 258.1, 258.1 and 257.9; prose 147.8 and
  147.3, 147.4 and 147.1; a cold prompt of 60,000 tokens 9,908 ms (5,883 tok/s) and 9,981 ms (5,840 tok/s) before,
  9,958 ms (5,854 tok/s) and 9,982 ms (5,840 tok/s) now. TP4_FITQ2 with the 2.60 map: story 151.7 and 151.6 tok/s
  before, 151.8 and 152.1 now; code 373.6 and 372.6, 372.3 and 374.4; prose 227.0 and 226.9, 226.9 and 227.1; 60,000
  tokens 9,445 ms (6,172 tok/s) and 9,438 ms (6,177 tok/s) before, 9,452 ms (6,168 tok/s) and 9,434 ms (6,179 tok/s)
  now.
- Host tests: all 255 programs in the debug build with the address and undefined-behaviour checkers, with the regression
  cases that hold a planted fault. 36 of them were built for `x86-64-v3` as well and passed.
- The other three builds (thread checker, profile, release): the same 255 programs in each, every program with its own
  exit code. All passed. `ds41f_split_program_dump_test` does not end within 50 minutes under the thread checker, so
  its 184 cases ran there five at a time, each in a process of its own (`--case=NAME`). Its last step, ten readings of
  `--rows`, ran in the other builds.
- The rest of `make check`: the Python tests (without the cases that need a pack on a second disk or the official
  client library), cppcheck and clang-tidy with no finding, the build without models, the second model's build and the
  self-test of the GPU checks.
- Not run: the stability runs, the comparison of the logits with v0.0.24-beta's, and `make card_tests`.

## v0.0.24-beta

The v0.0.24-beta release executable, built from source `fe8e9206f5d3b58bda692c53bb77fd1d52c7cb9c`, has SHA256:

```text
be38aacd00067341c73c6b437d3ef022b76929eef7100783f1c76de3572f066a
```

The whole `make check` ran on 30 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at that source, every
program with its own exit code: 252 native host programs in each of the four builds (v0.0.23-beta's 252), 20 python test
programs, the lints, 1,212 header compilations, cppcheck and clang-tidy (0 findings), the layering check, the build
without models, the second model's build and the audit of the 162 CUDA modules. All 1,008 runs of the host programs
passed the first time.

The published source differs from the release source in ten files, all manuals. A clean `make release`
of it gave the SHA256 above. The server-profile parser check with the release executable: 9 of 9 passed.

GPU evidence, checkpoint 1214: original weights on PP5, the public 2.9 bpw EXL3 map on TP4_EXL3, Morrowmake's 2.60 bpw
FITQ 2.0 folder (revision `7909f6e2e8`, "the 2.60 map") and AdrienBrault's 3.25 bpw one (revision `41d8f8f3b3`, "the
3.25 map") on PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2. Not every run was made with the release executable; each is named by
the first eight digits of its SHA-256.

| Executable | What it ran |
| --- | --- |
| `be38aacd`, the release | the logits against the earlier releases', n-gram tables on a drive, the speed table, five stability runs |
| `25083e5a`, the candidate before it | the same logits, two chat turns, the 3.25 map's quality, the stopped process, the other stability runs |
| `60b13eec`, before the review's last repairs | the same logits, the speed of the two start commands with a fifth card, a long prompt beside three users |
| `30c4e4c5` and `724b3a21`, with counters that show which steps ran | the quality of `--exactness=fast` on prose, code and technical texts, and on short chat prompts |
| `be8c3547`, an earlier build | the quality of `--exactness=fast` on long chat prompts |

- **The release executable's logits:** it gives the logits of the releases before in every bit, one session at a time.
  Golden 54 (54 cases, 7,969 positions) on PP5, TP4_EXL3, PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2 with the 2.60 map, and on
  PP4_FITQ2 with the 3.25 map; the 28 long prompts (3,584 positions) on PP5_FITQ2 and TP4_FITQ2 with both maps. The
  references are those of v0.0.23-beta's check. TP4_FITQ2 with the 3.25 map ran at 1,024 rows a chunk. `anemone
  capture` runs these prompts, one session without a server and without drafts, so this comparison covers the kernels
  and their arithmetic, not a server's schedule.
- **The candidate before the release** differs from it in one repair of host code, the step records for n-gram tables
  on a drive. All 162 GPU modules inside the two executables are the same bytes, so its runs stand for the release
  too.
- **N-gram tables on a drive.** The release executable's plain start with 100, 60 and 0 % of the tables in memory on
  PP4_FITQ2 (2.60 map) and PP5, with 100 and 60 % on PP5_FITQ2 (3.25 map) and TP4_FITQ2 (2.60 map). Each start answered
  15 prompts at temperature 0: seven alone, up to about 21,000 tokens, one of 48,000 beside three writers, and four
  together. Every text was the one with all tables in memory. v0.0.23-beta did not start with 60 % on PP4_FITQ2, PP5
  and PP5_FITQ2, nor v0.0.21-beta on PP5.
- **The fifth card and larger chunks.** On the 28 long prompts (3,584 positions) with the 2.60 map, `--tp_sum_card`
  gives the logits of the four cards alone at 4,096 rows a chunk in every bit, and 4,096 rows give those of 2,048.
- **The quality of `--exactness=fast` on TP4_FITQ2 with the 2.60 map,** against the original weights, KL in nats a
  token, the usual answers -> the fast setting. The limits were set before the runs; every step the setting changes
  was counted as run, and planted faults were seen.
  - Five cards, prose, code and technical texts: 96 texts of 6,000 to 31,000 tokens 0.019685 -> 0.020039 (12,288
    positions, 97.5 % upper end of the rise 0.000890, limit 0.001000); 36 texts of 400 to 3,700 tokens 0.024401 ->
    0.024455 (4,608 positions, 95 % upper end 0.000963, limit 0.001220).
  - Five cards, chat prompts: 48 of 500 to 3,500 tokens 0.008554 -> 0.008374, 48 of 9,000 to 31,000 tokens 0.000913 ->
    0.001152 (3,072 positions each, 95 % upper ends 0.000079 and 0.000657, limit about 0.001). The long ones ran with
    `--prefill_fast_math=29`, without the packed form of the joined step's sums that 61 adds.
  - Four cards: not settled. 24 chat prompts of 2,700 and 4,000 tokens 0.001419 -> 0.001220. The long natural texts rise
    by 0.000354 on average, but the upper end, 0.001026, is above the limit; the short ones end at 0.001545 with a limit
    of 0.001162.
- **The quality of `--exactness=fast` on TP4_FITQ2 with the 3.25 map,** the candidate before the release at 2,048 rows
  a chunk, KL and the share of positions with the original's first choice. No limit was set for these runs. The 28
  long prompts (3,584 positions): usual 0.027241, 95.45 %; fast on four cards (`--prefill_join_tail=0
  --prefill_fast_math=17`) 0.026693, 95.01 %; fast with the fifth card 0.026593, 95.06 %. 54 other long prompts (6,853
  positions): 0.030555, 94.51 %; 0.030898, 94.24 %; 0.029846, 94.38 %.
- **Two chat turns on the fast setting,** five cards, the 2.60 map, one session of a server: the second turn over the
  kept first one gives the same 129,280 logits whether its rows lie in one piece or wrap around the session's end; the
  first turn asked again, and with the kept prefix switched off, gives the same logits. A planted change of one bit was
  seen. The second turn's logits differ from those of a cold read of the same text by up to 1.16, as they may on
  TP4_FITQ2, whose arithmetic depends on a step's rows; the first choice was the same.
- **A stopped process.** TP4_FITQ2 with the 2.60 map, two users writing and two sending prompts of about 12,000
  tokens; the server was stopped (SIGSTOP) for six seconds again and again. v0.0.23-beta failed at the 6th stop and an
  earlier build of this version at the 9th, all with `CUDA_ERROR_LAUNCH_FAILED` on the CMP cards. The candidate before
  the release took 73 stops on four cards and 73 with the fifth card and the fast setting, and answered 20 prompts in
  each run.
- **Memory.** Four sessions of 1M with `--tp_sum_card` leave 664 MiB free on the fullest CMP card, 472 MiB with
  `--exactness=fast`.
- **Speed:** two starts of each executable a split, three for TP4_FITQ2 with the 2.60 map, the release and v0.0.23-beta in turns
  on a quiet machine. No row is more than 1.5 % slower than v0.0.23-beta's, the limit set before the run, and every text
  at temperature 0 is the same. The figures are in the [README](../README.md).
- **Stability runs:** the plain start at 1M, every session in use, with streams, whole answers, tools,
  JSON schemas, kept prefixes, clients that leave, a server stopped for a moment and an orderly end. No request failed,
  and no line of a failure stood in a server's log. Asked at temperature 0 beside others and alone, every answer was the
  same text; with `--exactness=fast` a text may differ there, which that run counted apart.

  | GPU split | Executable | Sessions | Minutes | Requests |
  | --- | --- | ---: | ---: | ---: |
  | PP5, original weights | `be38aacd` | 6 | 10.5 | 941 |
  | TP4_FITQ2, 2.60 map | `be38aacd` | 4 | 7.5 | 402 |
  | TP4_FITQ2, 3.25 map | `be38aacd` | 1 | 7.6 | 290 |
  | the same with `--concurrency=multiple --wide_rows=2048` | `be38aacd` | 1 | 7.4 | 307 |
  | PP4_FITQ2, 2.60 map, 60 % of the n-gram tables in memory | `be38aacd` | 10 | 8.6 | 167 |
  | PP5_FITQ2, 3.25 map | `25083e5a` | 16 | 9.2 | 528 |
  | PP4_FITQ2, 2.60 map | `25083e5a` | 10 | 5.9 | 129 |
  | TP4_FITQ2, 2.60 map, with the fifth card | `25083e5a` | 4 | 5.6 | 229 |
  | the same with `--exactness=fast` | `25083e5a` | 4 | 5.3 | 232 |

- **A lone writer whom others visit** on plain PP5: 140 visits beside four answers of 2,048 tokens, 170 of 170 texts the
  same as alone, 773 void steps met.

Measured later on 30 December 2026 with the same executable, after the release; no program changed:

- **The ten boot scripts** of [PRESETS.md](PRESETS.md), each with both maps: every start was up after 34 to 62 s with the
  sessions of 1M that page lists, answered a question and stopped cleanly. `systemd-analyze verify` took every unit.
- **First tokens** at ten prompt lengths from 40 to 60,000 tokens for all twenty starts: two starts of the server, three
  prompts a length in each, none read before, temperature 0. No request reported a reused token, and the second start gave
  the texts of the first.
- **Writing** with one to 18 users, the MIA benchmark with one to eight and Fraser's prompt, on the same twenty starts.
- **The logits of all twenty starts** on golden 54, the 28 long prompts and 54 other long prompts, against the original
  weights: the tables are in [PRESETS.md](PRESETS.md#quality-against-the-original-weights). `--tp_sum_card` alone gives the
  scores of the four cards alone, and on PP4_FITQ2 the long-prompt layout those of the fast setting.
- **PP5 on the original weights,** usual and with `--wide_rows=2048 --prefill_fast_math=1`: first tokens at the ten lengths and writing in two
  starts each, MIA, Fraser and the three quality sets. [README](../README.md#first-token-and-prompt-speed) and [ENGINES.md](ENGINES.md) have the tables.
- **The commands** the servers of all these runs ran with, as the runs wrote them down:
  [BENCHMARK_COMMANDS.md](BENCHMARK_COMMANDS.md).
- **TensorFold on the same four cards** at 150 W with the same 2.60 bpw map: first tokens, writing, MIA, Fraser and the
  three quality sets, 18,406 positions. [ENGINES.md](ENGINES.md) has the tables, the commands and the environment.
- **MoNaiZi-170HX with the original weights on the same five cards**, the PRO at 400 W, with a patch of ours that puts part of the
  experts on the PRO: the same tests and the same three sets, tables on the same page.

## v0.0.23-beta

The v0.0.23-beta release executable, built from source `9a10547ec45fc77592afa43a30ec61b3f21db827`, has SHA256:

```text
caaf100426b3f3cae94aa43d45e9410ccf6bcfa432397ca43f27aff4e34936d6
```

The whole `make check` ran on 29 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at that source, every
program with its own exit code: 252 native host programs in each of the four builds (v0.0.22-beta's 251), 19 python test
programs (19), the lints, 1,194 header compilations (1,194), cppcheck and clang-tidy (0 findings), the layering check,
the build without models, the second model's build and the audit of 155 CUDA modules (155). All 1,008 runs of the host
programs passed the first time.

The published source differs from the release source in nine files, all under the manuals: BUILD, INSTALL, README,
RELEASE_NOTES, USAGE, VALIDATION, MODEL_DATA, SERVER_PROFILES and the list of the profiles' commands. A clean `make
release` of it gave the SHA256 above. The server-profile parser check with the release executable: 9 of 9 passed.

GPU evidence, checkpoint 1214: original weights on PP5, the public 2.9 bpw EXL3 map on TP4_EXL3, Morrowmake's 2.60 bpw
FITQ 2.0 folder (revision `7909f6e2e8`, "the 2.60 map") and AdrienBrault's 3.25 bpw one (revision `41d8f8f3b3`, "the
3.25 map") on PP5_FITQ2, PP4_FITQ2 and TP4_FITQ2. Not every run was made with the release executable; each is named by
the first eight digits of its SHA-256. All of these are built from the release's kernel sources.

| Executable | What it ran |
| --- | --- |
| `caaf1004`, the release | the logits against the earlier releases', answers held to a JSON schema, the speed table, the stability runs |
| `106bfbb9`, built to write out the logits | decode steps of 8 rows; one user whom others join and leave |
| `f9be5162`, built to write out the logits | the index scan's kernels for long prompts |
| `f6e6841c` | PP4_FITQ2 with both maps, a chat and a picture |

- **The release executable's logits:** the release executable gives the logits of the releases before in every bit, one
  session at a time. Golden 54 (54 cases, 7,969 positions) on PP5, TP4_EXL3, PP5_FITQ2 and TP4_FITQ2 with the 2.60 map,
  against v0.0.21-beta's executable. The 28 long prompts (3,584 positions) on PP5_FITQ2 and TP4_FITQ2 with the 2.60 map,
  against v0.0.21-beta's logits, and with the 3.25 map, against v0.0.22-beta's kernels. Golden 54 on PP4_FITQ2 with the
  2.60 map, against v0.0.22-beta's executable with the same layout by hand. `anemone capture` runs these prompts, one
  session without a server and without drafts, so this comparison covers the kernels and their arithmetic. It does not
  reach a server's defaults, as the decode lane, shared steps, the chunks a turn and the draft's probe. For those the
  answers at temperature 0 were compared as texts, v0.0.22-beta's with this release's and `--draft_probe_rounds` 8 with
  3, and the stability runs ask them at 1M.
- **Long prompts.** `--index_span_kernels` 1 against 0 with one user on plain PP5 and on TP4_FITQ2 with the 2.60 map:
  cold prompts of 60K and 500K tokens and 8K more behind 500K kept, 656 drawn tokens a start: every token's logit the
  same in all 32 bits, in one pair of starts on PP5 and two on TP4_FITQ2. A planted fault was seen.
- **Decode steps of 8 rows.** `--step_shell_kernels` 32 against 0 with one user and with eight on PP5_FITQ2 (the 3.25
  map) and PP4_FITQ2 (the 2.60 map), 6,912 tokens each, and with one and four on plain PP5, 3,840 tokens: 0 with
  another logit. A planted fault changed all 18 answers of its start.
- **One user whom others join and leave** on PP5_FITQ2 with the 3.25 map, against the same requests with one user and
  one step a round: a story and a program of 2,048 tokens each, beside which one, two and seven others came and went,
  and a user alone; 9,600 tokens with the split's own draft and 9,600 with rounds cut in several steps (993 later
  steps, 618 of them void): 0 with another logit. A planted fault changed all 8 answers of the user alone.
- **Answers held to a JSON schema** on the release executable, PP5_FITQ2 with the 3.25 map and eight slots, with the
  default start, with `--pair_target_rows=16`, and with that and no shared steps: 18 of 18 answers fit the schema. With
  eight slots no step of 16 rows can run. What such a step does to a held answer is checked by host tests alone.
- **A card's failure.** `engine_pair_test` fails a prompt's step while another user's step flies on the decode lane.
  With the code before the mend that user got tokens behind the failure and an ordinary end; now the answer ends as
  failed.
- **The RTX PRO 6000's FITQ 2.0 chunk kernels** under NVIDIA's checkers: racecheck finds nothing at 16, 17 and 64 rows
  for one expert and initcheck nothing at 1, 7 and 8. Without the two mends racecheck counts 39,937 errors at 17 rows
  and 241,156 at 64, initcheck 10,240 at one row. The held form under memcheck and initcheck: nothing at 7, 8, 17, 25
  and 32 rows.
- **PP4_FITQ2** found the four CMP cards by itself, with 10 sessions of 1M on the 2.60 map and 2 on the 3.25 map, and
  answered a chat and a picture on both. Against the original weights its logits on golden 54 (7,969
  positions) give KL 0.0162 nats a token with the 2.60 map, captured with v0.0.22-beta's executable and the same layout
  by hand and equal in every bit on the release executable, and KL 0.0099, top-1 97.73 % and NLL 0.0970 beside 0.0859
  with the 3.25 map, captured with the release executable. Long prompts are not scored there.
- **The draft's probe.** `--draft_probe_rounds` 8 against 3, given by hand on a build of this source without the new
  default: PP5_FITQ2 with both maps and PP4_FITQ2 with the 2.60 map, two starts of three turns each; the answers at
  temperature 0 are the same texts ([USAGE.md](USAGE.md#knob-draft_probe_rounds)).
- **Speed:** the release executable against v0.0.22-beta's on 29 December 2026, in turns, two starts each (three on
  TP4_FITQ2 with the 2.60 map), nothing else running; README has the table, v0.0.22-beta's figures in brackets. TP4_EXL3
  did not change: every row within 0.6 %, with four sessions of 524,288 tokens within 1.0 %. Several users gained on
  PP5_FITQ2: 16 with the 2.60 map 673.5 tok/s (521.7), with the 3.25 map 601.7 (520.7). Two rows are slower, the first
  token of a cold 60K prompt beside three users: 16.75 s (14.82) on plain PP5, 16.92 s (15.94) on TP4_FITQ2 with the
  2.60 map. Those three get 158.2 tok/s (117.9) and 88.6 (64.5) meanwhile.
- **Stability runs:** the release executable at 1M of context, 29 December 2026, mixed users as in v0.0.22-beta's:
  streams and whole answers, three interfaces, tool calls, constrained JSON, wrong requests, users who leave, one
  conversation that grows, sessions put away in a folder and brought back, and the process stopped for 25 s in the
  middle of an answer; images too on the pipelines. No request failed, and every compared text at temperature 0 is the
  one the prompt gets alone. Plain PP5, six sessions, 1 to 12 users, prompts of up to 199,992 tokens: 10.5 minutes, 901
  requests, 734 of 734 texts the same, 22 of 22 codes of the growing conversation right up to 183,326 tokens, 154
  constrained answers, one of them cut at its token limit and the others in their form, 66 sessions put away and 391
  brought back. PP5_FITQ2 with the 3.25 map, 16 sessions, 22 users and 12 more clients that write long stories, prompts
  of up to 199,992 tokens: 10.2 minutes, 643 requests, all 16 sessions busy in 178 of 298 seconds, 502 of 502 texts, 12
  of 12 codes up to 199,992 tokens, 87 constrained answers, 109 sessions put away and 286 brought back. PP4_FITQ2 with
  the 2.60 map, 10 sessions, 5 and 16 users and 8 such clients, prompts of up to 99,984 tokens: 7.6 minutes, 250
  requests, all 10 sessions busy in 187 of 214 seconds, 196 of 196 texts, 10 of 10 codes up to 41,660 tokens, 34
  constrained answers, 59 sessions put away and 105 brought back. TP4_FITQ2 with the 2.60 map, four sessions, 1 to 10
  users, prompts of up to 99,984 tokens: 7.5 minutes, 393 requests, 330 of 330 texts, 14 of 14 codes up to 58,324
  tokens, 55 constrained answers, 37 sessions put away and 191 brought back. At temperature 1, 3 of 284 answers lack the
  code they were asked for, one on PP4_FITQ2 and two on TP4_FITQ2, all to one prompt that is held to JSON while its text
  asks for the five digits first. Five such answers in v0.0.21-beta's run were the model's own draws; these three were
  not asked again. Stopped under load the servers left with status 0 after 1.7 to 2.1 seconds, told every open request,
  and gave back all card memory. They were not started again on their folders this time.
- **Short prompts beside one user's long answers** on plain PP5: two starts of the release executable at 1M with the
  pattern of the fault that v0.0.22-beta mended: four answers of 2,048 tokens, two at temperature 0 and two at
  temperature 1 with a seed, and beside each one or two other users with prompts of 60 to 600 tokens, 140 times in each
  start, 138 and 136 of them from beginning to end inside the long answer. All 170 answers of each start are the texts
  their requests get alone. The second start had `--draft_lone_rounds=1`, which on plain PP5 only shows the counters:
  1,173 rounds ran in several steps, and 770 steps were void. The 169 answers that both starts asked for are the same in
  both. The counters do not say how often a prompt came while a void step was still running.

## v0.0.22-beta

The v0.0.22-beta release executable, built from source `984c5051eb46380176cc81e7497869bda382e274`, has SHA256:

```text
735177145e32b59a155ef352c27c1a2c6e6555dad395255a91426b1f18839c19
```

The whole `make check` ran on 28 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at that source,
every program with its own exit code: 251 native host programs in each of the four builds (v0.0.21-beta's 246), 19
python test programs (18), the lints, 1,194 header compilations (1,173), cppcheck and clang-tidy (0 findings), the
layering check, the build without models, the second model's build and the audit of 155 CUDA modules (153). Of the
1,004 runs of the host programs 1,003 passed the first time. One, `engine_pair_test` in the profile build, failed
while the machine was busy and passed when it ran again alone. The test wants a round with a draft for each of eight
sessions; one of them writes 7 tokens in all, and it wrote them while a prompt was still being read, where it gets
none. The answers were equal. This is a fault of the test's timing; the test is unchanged in this release.

The published source differs from the release source in nine files, all under the manuals: BUILD, INSTALL, README,
RELEASE_NOTES, USAGE, VALIDATION, MODEL_DATA, SERVER_PROFILES and the list of the profiles' commands. A clean `make
release` of it gave the SHA256 above. The server-profile parser check with the release executable: 9 of 9.

GPU evidence, checkpoint 1214: original weights on PP5, the public 2.9 bpw EXL3 map on TP4_EXL3, Morrowmake's 2.60 bpw
FITQ 2.0 folder (revision `7909f6e2e8`, "the 2.60 map") and AdrienBrault's 3.25 bpw one (revision `41d8f8f3b3`, "the
3.25 map") on PP5_FITQ2 and TP4_FITQ2. Not every run was made with the release executable; each is named by the first
eight digits of its SHA-256.

| Executable | Its 155 kernel modules | What it ran |
| --- | --- | --- |
| `73517714`, the release | the release's | the logits against v0.0.21-beta's, the 3.25 map's quality on TP4_FITQ2, the release executable's part of the cut rounds' gate, the speed table, the stability runs |
| `d7278053`, the release's source, built to write out the logits | all equal | the cut rounds' last gate; JSON answers in shared steps on PP5_FITQ2; TP4_FITQ2's shipped launches against the plain ones with several users |
| `118ea578` | all equal | the 3.25 map's quality on PP5_FITQ2; the 2.60 map's 28 long prompts on TP4_FITQ2 |
| `b8bd7f15` | all equal | cut rounds with the mend, the two earlier runs |
| `1b908204` | all equal | cut rounds with the mend's wait taken out |
| `11a0cb0d` | all equal | steps of up to four users beside a prompt and alone |
| `ef9c4c87`, `9ff08450` | all equal | conversations on their kept sessions (3.25 and 2.60 map), answers held to JSON, `--fitq2_fast=111` against 47 |
| `42fcc0cc` | 4 older | steps of two users beside a prompt |
| `9633bc67` | 11 older | `--index_span_kernels` |

The executables under the release's row are development builds; the host code of all but `d7278053` is older than the
release's.

- **The fault of cut rounds on PP5** (v0.0.16-beta to v0.0.21-beta, [release
  notes](../RELEASE_NOTES.md#fixed-in-v0022-beta)). On the host, `engine_pair_test` holds a cut round's void step back
  until the session's next step has run on the other queue, or for 300 ms: a session that writes on alone, one that goes
  to the decode lane, one that comes back from it and one that ends. Each answer is the one of uncut rounds. With either
  look at the void steps taken out, or with the wait at a command's end, its case fails in six runs of six. On cards,
  PP5 with the original weights and its default start but for `--step_shell_kernels=0`, development executables of 28
  December 2026, against the same requests with `--draft_round_steps=1`: four answers of 2,048 tokens one after another
  (a story and a program, temperature 0 and 1), while one or two other users came with a short prompt after every 24
  pieces of text. With only the mend's wait taken out, 135 prompts arrived during the four answers; in 60 cases a void
  step was still in flight when the writer changed its queue, and in at least 19 the writer's next step overtook it.
  Three of the four answers changed, their first other token the 225th, 416th and 1,273rd; the program at temperature 0
  stayed the same, and so did all 160 answers of the other users that were compared. With the mend, in two runs with 55
  and 51 such cases, one of them with the void steps held back: 166 answers and 8,749 tokens a run, 0 other in any of
  the 32 bits of a token's logit.
  The release's own source, built to write out those bits, on the default start: 47 such cases, 165 answers, 0 other;
  with the fault planted again 4 other, the four long ones. The release executable gives the same 165 texts.
- **Shared steps give each user the bits of a step of its own,** by the 32 bits of every drawn token's logit on
  PP5_FITQ2, development executables of 28 December 2026: 8 and 12 users beside a cold prompt of 60K tokens in steps of
  two against a step each, 38,784 tokens, the 3.25 map; steps of up to four users with 12 and 16 users alone and 5, 8,
  12 and 15 beside such a prompt, stories and code, temperature 0 and 1, 81,792 tokens with the 3.25 map (4,481 steps of
  three users, 1,135 of four) and 81,352 with the 2.60 map (4,341 and 1,047); conversations of three turns on their kept
  sessions, 28,032 tokens a form and map; answers held to JSON among free ones, 12,839 and 12,463 tokens. 0 tokens with
  another logit in all of them. The release's source, built to write out the logits, repeats the JSON answers of the
  3.25 map: 12,839 tokens, 1,128 shared steps, 0; the release executable gives the same texts.
- **Kernels of a decode step.** TP4_FITQ2 as shipped against its plain launches (`--fitq2_fast=0 --routed_first=0
  --tp_ring_live_rows=0 --step_shell_kernels=0`) at 1M of context, `--prefix_reuse=0`, temperature 0, prompts of 2,000
  to 5,000 tokens, answers of 384, every drawn token's logit in its 32 bits, 28 December 2026: one, two and four users
  at once on the 2.60 map, 14 answers and 5,376 tokens, at least 257 steps of two users and 179 of four on either side,
  0 with another logit; one and two users on the 3.25 map, two sessions by the [notes' start
  line](../RELEASE_NOTES.md#limits-of-v0022-beta), 6 answers and 2,304 tokens, at least 273 steps of two users, 0. With
  a fault planted in the steps of several users alone, on the 2.60 map, 2 of 4 answers changed with two users and 4 of 8
  with four, none with one. On PP5_FITQ2 `--fitq2_fast=111` against 47 with one user a step, 178 answers and 56,064
  tokens a map: 0.
- **The logits of v0.0.21-beta.** The release executable against captures by v0.0.21-beta's own (`6f8ff656`), every
  logit's digest a case, 28 December 2026: golden 54, 54 cases and 7,969 positions each, on PP5, on TP4_EXL3 (the 2.9
  bpw map), on PP5_FITQ2 (the 2.60 map, 32 layers from it) and on TP4_FITQ2 (the 2.60 map; the release with its fast
  launches, v0.0.21-beta with the plain ones), and 28 long prompts, 3,584 positions, on PP5_FITQ2 with the 2.60 map: 0
  cases with another logit in each. The 28 long prompts on TP4_FITQ2 with that map: 0 of 28, by `118ea578` against
  `b66fbc79`, a development engine whose 153 kernel modules are v0.0.21-beta's. A capture runs one session. Not compared
  with v0.0.21-beta: the long prompts on PP5 and on TP4_EXL3, and golden 435 on any split.
- **Prompts.** `--index_span_kernels` 1 against 0 on PP5_FITQ2 with the 3.25 map: a cold prompt of 500K tokens, one of
  60K and 8K more behind 500K kept, every drawn token's logit the same.
- **Quality of the 3.25 map on PP5_FITQ2** (all 40 layers of routed experts, 16 sessions of 1M; development executable
  `118ea578`, whose 155 kernel modules are the release's) against the original weights' logits: golden 54, 7,969
  positions, KL 0.0098 nats a token, the same first choice at 97.64 %, NLL 0.0971 beside the original's 0.0859; 28 long
  prompts, 3,584 positions, KL 0.0289, 94.31 %, NLL 0.3315 beside 0.2969. With 32 of the 40 layers from the folder
  0.0090 and 97.88 %, 0.0239 and 95.17 %. The default launches against the plain ones (`--fitq2_fast=0 --routed_first=0
  --core_row_blocks=2 --index_span_kernels=0`), every bit of every logit: 0 of the 54 golden prompts differ, and 0 of
  the 10 long ones compared; the other 18 long ones were not compared. Golden 435 there, 66,272 positions: KL 0.0120,
  97.74 %, NLL 0.0955 beside 0.0836. On TP4_FITQ2, one session of 1M, the release executable's plain start: golden 54 KL
  0.0095, 97.77 %, NLL 0.0960; the 28 long prompts 0.0272, 95.45 %, 0.3278; its default launches against the plain ones:
  0 of the 54 golden and 0 of the 28 long prompts differ. Golden 435 was not run there.
- **Speed:** the release executable against v0.0.21-beta's on 28 December 2026, in turns, two starts each (three on
  TP4_FITQ2 with the 2.60 map), no other work on the cards, other work on the machine on 4 of its 192 CPU threads on
  average and 25 at most; README has the table, v0.0.21-beta's figures in brackets. PP5 and TP4_EXL3 did not change:
  every row within 0.6 %, TP4_EXL3 with four sessions of 524,288 tokens too. Several users gained: 16 on PP5_FITQ2
  with the 2.60 map 517.0 tok/s (352.0), four on TP4_FITQ2 with it 347.3 (281.7). One row is slower, the first token
  of a cold 60K prompt beside three users on PP5_FITQ2: 18.17 s (13.32) with the 2.60 map, 17.53 s (13.75) with the
  3.25 map. Those three get 174.6 tok/s (62.0) and 184.7 (64.4) meanwhile.
- **Stability runs** of the release executable at 1M of context, 28 December 2026, mixed users as in v0.0.21-beta's:
  streams and whole answers, three interfaces, tool calls, constrained JSON, prompts of 40 to 200,000 tokens, wrong
  requests, users who leave, one conversation that grows, sessions put away in a folder and brought back, and the
  process stopped for 25 s in the middle of an answer. Every compared text at temperature 0 is the one the prompt gets
  alone. PP5_FITQ2 with the 3.25 map, 16 sessions, 1 to 22 users, images too: 16.4 minutes, 1,618 requests, 1,327 of
  1,327 texts the same, 26 of 26 codes of the growing conversation right up to 416,650 tokens, 239 constrained answers
  right, 82 sessions put away and 630 brought back. TP4_FITQ2 with the 2.60 map, four sessions, 1 to 10 users: 17.0
  minutes, 1,304 requests, 1,091 of 1,091 texts, 30 of 30 codes up to 208,325 tokens, 179 constrained answers, 87
  sessions put away and 767 brought back. The first run missed one rule of its own: no look, one every ten seconds, saw
  all 16 sessions busy, 14 at the most, because one user's requests start in order and one whose session is loading
  holds the later ones back. PP5_FITQ2 therefore ran again with 12 more clients that write long stories: 9.7 minutes,
  516 requests, all 16 sessions busy in 180 of 268 seconds, 398 of 398 texts the same, 10 of 10 codes up to 166,660
  tokens. No request failed. Stopped under load the servers left with status 0 after 2.1 to 2.6 seconds, told every open
  request, and gave back all card memory. Started again on the folders of the first two runs, they went on with 8 of 8
  and 4 of 4 answers that the stop had cut, and gave 16 of 16 texts again on each, the longest prompt 199,992 tokens.
- **The answers without their code in v0.0.21-beta's stability run** (5 of 337 at temperature 1) are the model's own
  draws. Asked again with the same seeds by the release executable, with the default FITQ 2.0 kernels and with the plain
  ones (`--fitq2_fast=0`), on PP5_FITQ2 and on TP4_FITQ2 with the 2.60 map, all five are equal token for token between
  the kernels. They were asked for JSON while the prompt's text asked for the five digits first; 48 more such answers
  and 20 without the format are equal too, and of those 20 none lacks its code.

## v0.0.21-beta

The v0.0.21-beta release executable, built from source `88897f013605f14318bef3bfb3e0b3e9d75f720a`, has SHA256:

```text
6f8ff656d5e8d3cb288d657e2f0b6fe52b68e243005da7015aa533d2ba385959
```

The whole `make check` ran on 27 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at that source: 246
native host programs in each of the four builds (v0.0.20-beta's 230), 18 python test programs, the lints,
1,173 header compilations (1,095), cppcheck and clang-tidy (0 findings), the second model's build and the audit of 153
CUDA modules (143). Of the 984 runs of the host programs 983 passed the first time. Four things failed. None is a fault
of the executable, and all were mended after it:
- **`make_virtual_pack_test`,** a python test. It held the map tool's codebooks against the engine's table of weight
  formats, which has FITQ 2.0 since this release. The tool makes no FITQ 2.0 map. A first mend took the entry out of one
  of the test's three tables only, and the test failed again when all python tests ran on the changed text; the second
  mend takes it out before any table is filled, and holds it to be no codebook of the tool.
- **`slot_width_test`,** the other python test, which wants every shift of a one in the sources classified by what its
  amount is, so that no mask of 32 or 64 bits is indexed by a session slot. 36 shifts of FITQ 2.0, of the experts'
  builder and of the router were new to it. `make` stops at the first test that fails, so this one was seen only when
  the first was mended. Each of the 36 was read: codes (16 at most), the keys of a JSON object (16), the powers of two
  of a block's step (8), lanes, a step's row (8) and an expert's place in a word of 32; none is a session slot. They are
  classified now, each in its own file, and the check still refuses a session slot planted at six of them.
- **`server_test`, one run of the profile build** on the busy machine (load above 200), in the case of a connection that
  the process has no descriptor for. The test took every free descriptor again before the server had closed its end of
  the connection before, so the next one was answered at once, 20 turns in a row. Alone, at the end of the check, the
  same test passed. With the server's closing made late by 5 ms the old test fails in 3 of 3 runs, beside 48 busy loops
  on four CPUs in 7 of 8. The mended test waits until both ends are free: 3 of 3 runs pass with the same delay, 20 of 20
  side by side beside 64 busy loops, and two each in the debug, thread and release builds. The server was right: such a
  connection waits in the listening queue, is tried again and is answered once a descriptor is free.
- **`release_audit`.** Its list of required traps lacked 21 kernels of FITQ 2.0 (13 of a step's on the CMP cards, 8 of
  the PRO's). Each stops on a code that is not among its own. No folder can lead there: a launch's codes and the codes
  in the card's table are read from the same widths, and an unknown code is refused while the folder's manifest is read.
  The list now holds exactly those 21, compared with the modules' disassembly. The audit itself fails on a trap that is
  not listed; it does not notice a listed kernel that has none.

The published source differs from the release source in 13 files: nine documents, those three tests and that list
(`source/models/deepseek_v41_flash/module.mk`, read by the audit alone). A clean `make release` of it gave the SHA256
above; on it all python tests, the lints, the header compilations, the layering check and the audit ran again and
passed. The server-profile parser check with the release executable: 9 of 9.

GPU evidence, checkpoint 1214: original weights on PP5, the public 2.9 bpw EXL3 map (SHA-256 `6645f0bf...`) on TP4_EXL3,
the published hybrid map on TP4_FITQ, and Morrowmake's 2.60 bpw FITQ 2.0 folder (revision `7909f6e2e8`) on PP5_FITQ2 and
TP4_FITQ2. Not every run was made with the release executable. Each is named by the first eight digits of its SHA-256; a
twin is the same source that also prints the bits of every drawn token's logit, or has a planted fault:

| Executable | Its 153 kernel modules beside the release's | Its runs |
|---|---|---|
| `6f8ff656`, the release | | the gate on the release executable, golden 435, the speed table, the run on an elastic pool; the card tests, run on its build's kernels |
| `b66fbc79`, twin `66975528` | all the same bytes | FITQ 2.0 fast against plain: golden 54, the 28 prompts, the one of 27,901 tokens and the steps on TP4_FITQ2 at rotation 4, golden 54 on PP5_FITQ2; the two stability runs at 1M; shared chunks |
| `a35c7d8d` | all the same bytes | the 28 prompts on PP5_FITQ2; `--fitq2_original_from=36`; the steps and the 28 prompts at rotation 0; golden 54 on TP4_FITQ |
| `893c102a`, twin `72321ee4` | all the same bytes | the start at 262,144 tokens; two prompts at once on PP5; `--engram_ahead` on TP4_FITQ |
| `5fe8929e`, twin `084bdff8` | all the same bytes | the decode lane |
| `e16df542`, twin `9a8663ad` | all the same bytes | last chunks of up to 448 rows, `--routed_first` |
| `379f5582`, twins `a66caa6d`, `a8a088e6` | 137; older: FITQ 2.0's routed experts, router, site front, image routing, draft, and on CMP cards the attention core and the index scan | `--engram_ahead` on TP4_EXL3 and TP4_FITQ2; golden 54 on TP4_EXL3 against v0.0.18-beta's; golden 54 and the 28 prompts at rotation 0 |

`b66fbc79` differs from the release in four things: the default `--prefill_decode_share=22` of TP4_FITQ2's BATCH serve
(20 there; its stability run was given 22), the place of one field in a structure that lies in host memory only
(`snapshot_segment`), the help and the documents, and the version line.
- **Logits equal to v0.0.20-beta's in every bit:** golden 54 on PP5 and on TP4_EXL3 at its default rotation,
  `--exl3_expert_rotation=3`, 7,969 positions each, on the release executable; golden 54 on TP4_FITQ with the hybrid
  map, 7,969 positions (`a35c7d8d`). TP4_EXL3 also equals v0.0.18-beta's (`6f8ff656`). The gate's script ended with
  status 1 on TP4_EXL3: the reference has no record of its rotation, the script took it for 0 and did not compare. The
  digests were compared behind it, all 54 are the same.
- **FITQ 2.0, fast launches against plain ones, every bit of every logit.** On the release executable: golden 54,
  7,969 positions each, on PP5_FITQ2 and on TP4_FITQ2 at its default rotation, `--exl3_expert_rotation=4`, with prompt
  chunks of 2,048 rows: 0 cases with another logit. On development executables:
  - PP5_FITQ2: golden 54 (`b66fbc79`) and 28 prompts of 2,049 to 4,645 tokens (3,584; `a35c7d8d`).
  - TP4_FITQ2 at rotation 4, prompt chunks of 2,048 rows: golden 54; the 28 prompts, with an expert call a half chunk
    (the default) and a call a chunk; one prompt of 27,901 tokens (`b66fbc79`); golden 54 with the last four layers
    original (`--fitq2_original_from=36`, `a35c7d8d`).
  - TP4_FITQ2's steps of 2, 5, 7 and 8 rows at rotation 0 (`a35c7d8d`) and of 2, 3, 4, 5, 7 and 8 rows at rotation 4
    (`b66fbc79`), each against a plain capture of the same rows; golden 54 and the 28 prompts at rotation 0 against the
    first captures of the plain launches (`379f5582`, the 28 also with `a35c7d8d`).
  - These are captures: one session, one request at a time, a context of 32,768 tokens. They say nothing about
    `--engram_ahead`, which a capture does not run, nor about several users.
- **FITQ 2.0's kernels:** 438 cases on a CMP 170HX and the same 438 on the RTX PRO 6000 against a scalar decode on the
  host, 0 failures: all sixteen codes, pairs of codes that the served folder does not have too, and 144 cases whose sums
  come near or past 2^31.
- **What acts between chunks and requests, by the 32 bits of every drawn token's logit on a server:**
  - `--engram_ahead` 1 against 0 on TP4_FITQ (hybrid map, `72321ee4`): 12 prompts one at a time (731
    drawn tokens behind 110,731 prompt tokens) and 8 two at a time (512 behind 74,125), 0 with other logits. A planted
    wrong n-gram row changed the logits of all 12.
  - The same on TP4_EXL3 (`a66caa6d`), 65,536 tokens of context, chunks of 2,048 rows: 108 prompts one at a time (8,850
    drawn tokens behind 499,048) and 8 two at a time (512 behind 132,621), 0 with other logits. With a planted fault in
    every chunk of more than 101 rows gathered ahead (one row holds its neighbour's n-gram rows and is believed) 14 of
    14 prompts of 4,098 to 4,647 tokens had other logits from the first drawn token on; without it 0 of the same 14.
  - TP4_FITQ2 (`a66caa6d`) at rotation 4, its defaults `--engram_ahead=1` and `--tp_split_overlap=5` against 0 and 7:
    the same 108 and 8 prompts, once at 1,048,576 tokens of context with chunks of 2,048 rows and once at 65,536 with
    1,024, 8,844 and 512 drawn tokens each time, 0 with other logits. A planted wrong row changed the logits of all 14
    prompts tried.
  - TP4_FITQ2's last chunks of up to 448 rows and `--routed_first`, rotation 4, prefix reuse on, 72 prompts one at a
    time (1,728 drawn tokens) and 28 two at a time (1,643), `e16df542`: `--prefill_tail_rows=448` with
    `--routed_first=1` against 128 with 0 at 1,048,576 tokens of context, four sessions, chunks of 2,048 rows; and 448
    against 128, both with `--routed_first=0`, at 262,144 tokens, 15 sessions, 1,024 rows: 0 with other logits in all.
  - Two planted faults in the same run. A wrong n-gram row gathered ahead and believed: 58 of the 72 prompts had such a
    chunk, all 58 had other logits; of the 14 without one 5 were the same and 9, later turns of a chat whose first part
    had been read with the fault, were not. The routed experts' second product no longer waits for the shared expert's
    rows in layer 20: seen in 39 of the 72. That run ended with exit 1: its check asked for a difference in all 72
    prompts and so counted the 5 that had no planted chunk as missed.
  - Only a prompt with a second chunk exercises `--engram_ahead`: 54 of the 108 prompts and all 8 of the pairs are
    longer than 2,048 tokens. The other 54 are the short golden prompts; 51 of them have at most 86 tokens and say
    nothing about it.
  - The decode lane, with prompts that arrive, end and are cancelled beside decoders (63 requests a comparison, 6
    cancelled while they were read and 6 while they were answered), `084bdff8`: `--decode_lane=2`
    against 0 on PP5_FITQ2 (8,532 tokens, 95 changes to the second queue and 99 back) and on PP5 (8,568 tokens, 105 and
    107), and on PP5 with `--decode_lane_hold=100`, as `--focus=decode` sets it (8,554 tokens, 111 and 112): 0 requests
    with another token or logit.
  - The same requests with `--decode_lane=1`, PP5_FITQ2's default, against 0: 8,526 tokens, 120 changes to the second
    queue and 128 back, 0 of 63 requests with another token or logit.
  - Prompts that share chunks on PP5_FITQ2 (`66975528`): eight pairs sent at once, 429 to 6,996 tokens a
    prompt (41,833 together), against each of the sixteen alone with `--prefill_shared_chunks=0`: 0 of 16 answers with
    another token or logit (1,536 tokens) with 32 layers from the folder, with 40, and with `--fitq2_dense=1` (against
    its own answers alone). All eight pairs shared a full chunk, and in all eight one prompt ended inside it. A start
    with `--numerics=relaxed`, which has another order of sums, differed in 16 of 16.
- **Two prompts at once on PP5, original weights,** `--prefill_cone_skip` 1 against 0 (`893c102a`): 16 of
  16 answers the same, 1,536 tokens; in all 8 pairs one prompt ends inside a full chunk while the other goes on.
- **Quality of FITQ 2.0 against the original weights' logits:** RELEASE_NOTES.md; the 435 golden prompts on the release
  executable, PP5_FITQ2 and TP4_FITQ2 (`--exl3_expert_rotation=4 --tp_split_overlap=5 --routed_first=1`).
- **PP5_FITQ2's `--decode_lane=1` is a default by a stated exception.** The comparison of 0 and 1 did not pass its own
  rule: a cold prompt of 54K tokens alone has its first token after 9.205 s with 1 and 9.197 s with 0, later in each of
  four pairs. The exception was made for what 1 gives beside that prompt: one answer of prose at 62.8 tok/s in place of
  9.9, one of code at 133.4 in place of 25.9, and three together, two of prose and one of code, at 92.8 in place of
  46.2. 1M of context, 18 sessions, 1,024 rows a chunk, temperature 0, two starts each, while other work ran on the
  machine; 42 compared texts the same (`5fe8929e`).
- **Stability runs,** mixed users: streams and whole answers, three interfaces, tool calls, constrained JSON, wrong
  requests, users who leave, and one conversation that grows; more prompts than sessions, so that sessions are put away
  in a folder and brought back; once the process stood still for 25 s in the middle of an answer. PP5_FITQ2 at 1M
  (`b66fbc79`), 18 sessions, 1 to 24 users, images too: 16.9 minutes, 1,882 requests, 1,514 of 1,514 compared texts the
  same, 27 of 27 codes of the growing conversation right up to 583,325 tokens, 304 constrained answers right, 64
  sessions put away and 739 brought back. TP4_FITQ2 at 1M (`b66fbc79`, `--prefill_decode_share=22` given), four
  sessions, 1 to 10 users: 10.6 minutes, 761 requests, 625 of 625 texts the same, 20 of 20 codes up to 166,660 tokens,
  108 constrained answers right, 50 sessions put away and 362 brought back, at the least 484 MiB free on a card. No
  request failed. Stopped under load the servers left with status 0 after 2.2 and 2.4 seconds, told every open request,
  and gave back all card memory. At temperature 1, where texts are not compared, 5 of 337 answers lacked the code of
  their prompt.
- **TP4_FITQ2 on an elastic session pool,** 1M of context, the release executable. With the pool's own size the start
  counts 37 sessions, has 6,189 MiB of pool on card 0 (8,013 to 8,277 on the others), answers and leaves with 0. Eight
  sessions in a pool cut to 81,920 tokens (`--session_pool_tokens`, a setting for tests), nine users, 7.2 minutes: 54 of
  54 compared texts the same, 20 of 20 asked again behind them too, 5 clients left, the server left with 0 after 2.6 s
  and gave back all card memory. That run did not show what it was made for: only five sessions were let in at once,
  they never outgrew the pool, and no session was paused. A second run did: four sessions in 51,200 tokens, prompts of
  3,855 to 5,223 tokens with answers of 2,266 to 2,690, 6.3 minutes. Nine sessions were paused and all nine came back,
  the longest after 5.7 s; 30 of 30 compared texts the same, 15 of 15 asked again behind them too and 4 that went on
  from their checkpoint; 4 clients left; no request failed. Stopped while a session was paused, the server told all five
  open requests, left with 0 after 2.3 s and gave back all card memory. With 73,728 tokens the start was refused, as it
  should be: eight sessions' first steps take 272 MiB on a card and that number backs 256.
- **A start of TP4_FITQ2 at 262,144 tokens**, its defaults (`893c102a`): 15 sessions with prompt chunks
  of 1,024 rows (11 would fit with 2,048), one prompt of 32,771 tokens, then eight at once, 0 failed requests; at the
  least 514 MiB free on a card throughout.
- **Card tests:** `make card_tests` as a whole was not run. 126 of the 153 kernel modules are the same bytes as in
  v0.0.20-beta's executable, whose section below has all 108 runs. The other 27 are ten new ones of FITQ 2.0; on both
  kinds of card the router, the site front, image routing, the draft and the original weights' experts in two forms; on
  the RTX PRO 6000 these experts' two native forms; on CMP cards the attention core, the index scan and the relaxed
  trunk. They hold 28 changed and 351 new kernels. The card tests that launch these from inputs of their own passed on
  the release build: 20 programs on CMP 170HX cards and 18 on the RTX PRO 6000 (one of the 18, the relaxed experts', has
  nothing but refusals to check there), 0 failures; so did FITQ 2.0's routed experts, the 438 cases above, on an earlier
  build of the same kernel sources with the same compiler flags.
- **Speed,** the release executable alone on the cards, no build and no test of ours beside it, 28 December 2026: PP5,
  PP5_FITQ2 and TP4_FITQ2 at 1M (README.md), TP4_EXL3 with `--engram_ahead` 1 and 0 (RELEASE_NOTES.md). Two starts each,
  the second time in the reverse order; a third of PP5_FITQ2, whose first two were 4 % apart for four users. Then
  v0.0.20-beta's release executable (`99d2c93f`) against this one on PP5 and TP4_EXL3, two starts each in the order old,
  new, new, old: every text the same, nothing measured slower (README.md, the second table).

## v0.0.20-beta

The v0.0.20-beta release executable, built from source `c6df07ba2dd181ff215233eb3ffb5bf7bed940c0`, has SHA256:

```text
99d2c93f611d905ebf0b0153c53cd1b0c10d4443fcb8a1dca5ca62f842acc03e
```

The whole `make check` ran on 26 and 27 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at source
`432c400f2bc54f8d1dfc72916de8160a6609183d`: 230 native host programs in each of the four
builds (v0.0.19-beta's 218), 18 python test programs, the lints, 1,095 header compilations (1,056), cppcheck and
clang-tidy (0 findings), the second model's build and the audit of 143 CUDA modules. Two long
programs of the thread build (`ds41f_split_program_dump_test`, `ds41f_tp_session_fit_test`) ran in parts side by side. Two tests were
mended after it, in the tests alone: the check of shift amounts did not know two new masks by name, and `engine_pool_test`
asked for its second session by the clock and came too late on the busy machine in three runs (another case each time). On
the published source both pass, the second in 12 of 12 runs side by side, three in each of the four builds, and the python tests, the
lints, the analysis and the audits ran again and passed. The release source differs from the checked one in the manuals and
in the help text that is compiled in (of 593 object files that one alone), the published source from the release source in
those two tests and in documentation. A clean `make release` of an export of the release source gave the
SHA256 above. The server-profile parser check with the release executable: 7 of 7.

GPU evidence, checkpoint 1214, original weights on PP5 and the public 2.9 bpw EXL3 map (SHA-256 `6645f0bf...`) on TP4_EXL3:
- **Logits equal to v0.0.19-beta's in every bit,** on the release executable: golden 54 on PP5 and on TP4_EXL3, 7,969 positions each.
- **Stability runs** on the release executable: PP5 at 1M, six sessions, 1 to 16 mixed users, 14.6 minutes, 1,294 requests,
  1,028 of 1,028 compared texts the same, 23 of 23 codes of the growing conversation right up to 536,659 tokens; TP4_EXL3 at
  512K on BATCH (elastic pool, 21 sessions), 1 to 16 mixed users, 14.7 minutes, 937 requests, 737 of 737 texts the same, 20 of
  20 codes up to 166,660 tokens; TP4_EXL3 at 128K, four sessions on an elastic pool of 40,960 tokens that runs out, 11.2
  minutes, 35 of 35 texts the same, four sessions paused and all four back. No request failed in any of them. Stopped under load
  the servers left with status 0 after 2.2, 13.3 and 2.3 seconds and told or finished every open request. Resident memory stood
  still: PP5 198.6 and 198.7 GiB, TP4_EXL3 198.4 GiB at the start and the end.
- **Card tests:** 108 runs of `make card_tests`: 100 passed, 8 had nothing to compare, none failed (the source of the check above; the same kernels).
- **A card that hangs** (one launch of a real server that never comes back, by a stand-in for the driver's call): PP5 with its
  pipeline, a stream alone, a prompt beside it and a prompt alone, and TP4_EXL3 with two steps in flight end the open answers
  with an error after 10.0 to 15.8 s and the process with status 3 and the line that names card and call after 22 to 23 s at
  a limit of 20 s; TP4_EXL3 on BATCH after 124 s at the default limit, its answer broken off. v0.0.19-beta's way ended by SIGALRM
  after 134 s without a line.
- **A paused session of the elastic pool** (`--session_pool_growth`, off by default) comes back with the text it has alone: paused at
  35,002 tokens, 4,000 tokens drawn.
- **Speed was not measured:** the README's speed tables are v0.0.18-beta's.

On development executables whose changes are all in the release's source: logits equal to v0.0.19-beta's in every bit on TP4_FITQ's
hybrid and K3 maps and TP4_EXL3, golden 54 and long54 each, and K3 with `--exl3_expert_rotation=2` on golden 54 (seven sets of
54 files); the longest driver call of a healthy server with four prompts of 281,000 tokens at once: 246 ms on PP5, 14.3 ms on
TP4_EXL3.

## v0.0.19-beta

The v0.0.19-beta release executable, built from source `d8aaf4cec726f32af7044b6a1630cae801e383e7`, has SHA256:

```text
82256c324f05974a782450afbb58a490d1b5414cefd03ef1bc2f1846e7b7dff5
```

The whole `make check` ran on 24 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at the
release source and passed (every target): 218 native host programs in each of the four builds (v0.0.18-beta's 215), 18
python test programs, the lints, 1,056 header compilations (1,035), cppcheck and clang-tidy (0 findings), the second
model's build and the audit of 143 CUDA modules. A clean `make release` of an export of the release source
gave the SHA256 above; two builds in other folders gave it too. The published tree's code is the release source's.
The server-profile parser check with the release executable: 7
of 7.

GPU evidence, checkpoint 1214, original weights on PP5, the public 2.9 bpw EXL3 map (SHA-256 `6645f0bf...`) on TP4_EXL3
and the two published maps on TP4_FITQ. On the release executable itself (24 December 2026):
- **Logits equal to v0.0.18-beta's in every bit:** PP5 on golden 54 (54 cases, 7,969 positions); TP4_EXL3 on golden 54
  (7,969 positions) and long54 (54 cases, 6,751 positions), v0.0.18-beta with `--exl3_expert_rotation=3`, this release's
  default.
- **Stability runs,** a server of its own under 1 to 16 mixed users (streams, whole answers, tool calls, wrong requests,
  clients that leave, one conversation that grows), every prompt with a code of its own to give back, each compared with
  its answer alone: PP5 at 1M, 15.0 minutes, 1,010 requests, 829 of 829 compared texts the same, 23 of 23 codes of the
  growing conversation right up to 536,659 tokens; TP4_EXL3 at 512K (elastic pool, 21 sessions), 14.5 minutes, 775
  requests, 572 of 572 texts the same, 25 of 25 codes up to 208,325 tokens; no failure in either. Stopped under load
  both servers left within 2.6 seconds and told every open request.
  TP4_EXL3 once more for 52.9 minutes: 6,670 requests, 4,945 of 4,945 texts the same, 75 of 75 codes, no request failed.
  The server's resident memory rose once, by 174 MiB between minutes 30 and 36, and by 7 MiB in the 17 minutes after. The
  pages that hold anything but zeros did not grow (1,737 MiB, 15 minutes and some 2,000 requests later 1,727), and an
  earlier build's two servers showed one such step each (150 and 143 MiB) and the same size at the end. That points
  to Linux's huge pages, which fill areas in partial use up to 2 MiB with zeros, and not to the server; it is not proven
  page by page, as no count was taken before the step.
- **Clients that leave,** PP5 at 1M, six sessions: 32 requests left in the middle of their prompt or answer; 154 of 154
  texts of the others, and of the same requests asked again, equal their reference.
- **TP4_EXL3 at its defaults** (BATCH, 512K, 8 sessions, elastic pool): 160 of 160 answers the same alone, together, in
  two turns and through two storms of clients that leave.
- **Eight long sessions together:** 8 of 8 texts equal those alone on TP4_EXL3 and on PP5 (8 sessions of 512K).
  Once more with 1,536 tokens an answer: 8 of 8 texts equal on both, all eight drawing at the same time for 20.3 s on
  TP4_EXL3 and 17.3 s on PP5, each with a slot of its own.
- **Card tests:** all 108 runs of `make card_tests`'s 82 programs, on the source before the last merges, whose 143 CUDA
  modules are the release's byte for byte: 100 passed, 8 had nothing to compare on their card, none failed (36 had run
  at the release, the rest after it). Three programs (the router's,
  the wide router's and the site front's) failed in v0.0.18-beta by their own fault: they placed their matrices where a
  table's entry may not name them.
- **Session counts:** 49 counts of the manuals and the release notes equal the start's own fit, on the reference machine's
  free memory (no card used).
- **Speed was not measured:** the README's speed tables are v0.0.18-beta's.

Without a card, against v0.0.18-beta:
- **No start holds fewer sessions than it was asked for or than v0.0.18-beta gave:** 1,800 starts of TP4_EXL3, 2,016 of
  both TP splits with `--concurrency=multiple` and 9 to 32 sessions, 4,050 of TP4_EXL3's elastic pool with
  `--wide_rows=1024`.

On development executables whose changes are all in the release's source:
- **Long stability runs** (source `26cc3a101`): PP5 at 1M for 52.4 and 52.9 minutes, 18,213 requests, no failure; the
  server's own memory grew by 6.9 MiB in the second run's last 29 minutes. TP4_EXL3 at 512K for 52.4 minutes, 6,126
  requests, 72 of 72 codes up to 208,325 tokens; TP4_EXL3 at 1M for 16.9 minutes.
- **The checked kernels** (debug build) serve TP4_EXL3 on BATCH: 288 of 288 texts equal the release build's. In
  v0.0.18-beta two of their checks stopped the cards on a slab without a row, which the kernels allow and skip.
- **A card that refuses memory:** four CMP cards filled up to about 3 MiB: 320 of 320 refusals came from the call that
  asks for the memory, the one that fails one request alone.
- **`--exl3_prefill_form=1`:** the INT8 products against their host reference on the CMP cards, 18 of 18 cases; its
  quality and speed in SERVING.md.
- **TP4_EXL3's `--rows=8,6`:** logits equal in every bit to `--rows=8`'s on golden 54 (7,969 positions) and long54even
  (6,853).

## v0.0.18-beta

The v0.0.18-beta release executable, built from source `3654aee2ce9abbfb9fe93a2c725dbe441163d0df`, has SHA256:

```text
bcece9879e8b3b8cf966237df91e7d47b287c9019179b24a2a0c01c385910e5c
```

The whole `make check` ran on 23 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at the release source
and passed (every target): 215 native host programs in each of the four builds (v0.0.17-beta's 211), 18 python test
programs, the lints, 1,035 header compilations (1,017), cppcheck and clang-tidy (0 findings), the second model's build
and the audit of 143 CUDA modules (135). A clean `make release` of an export of the release source gave the SHA256
above; the published tree's code is the release source's. The server-profile parser check with the release executable: 7
of 7.

GPU evidence, checkpoint 1214, original weights on PP5 and the two published maps on TP4_FITQ. The gates of the release
executable itself (23 December 2026):
- **PP5's logits** (equal): golden 54 equal to v0.0.17-beta's in every bit (54 cases, 7,969 positions), and 16 long
  prompts of 1,025 to 53,865 tokens equal in every bit, at the defaults and with `--focus=prefill`.
- **PP5's session counts**, original weights, `--session_slots=max`, each start answered (v0.0.17-beta's release
  executable in brackets): 12 sessions of 512K (11), 23 of 256K (17), 40 of 128K (25); with `--concurrency=multiple` 8
  sessions of 1M (6), 16 of 512K, 30 of 256K, 50 of 128K, 68 of 64K.
- **TP4_FITQ's logits:** on both FITQ maps every case's logits have the SHA-256 of v0.0.17-beta's executable: golden 54
  (54 of 54 on K3, 54 of 54 on the hybrid, 7,969 positions a map); long54even (54 of 54 on K3, 54 of 54 on the hybrid,
  6,853 positions a map); long54 (54 of 54 on K3, 54 of 54 on the hybrid, 6,751 positions a map); long54even with
  --fitq_prefill_form=0 (54 of 54 on K3, 54 of 54 on the hybrid, 6,853 positions a map); all at 32K of context with
  2,048-row chunks and `--rows=8,6`.
- **TP4_FITQ's starts:** each of 6 starts held exactly the sessions and rows of the start's fit and answered one user:
  K3 at 1M on the static pool: 2 sessions at 1,024 rows by default, 1 session at 2,048 rows with `--concurrency=single`;
  K3 at 1M on the elastic pool: 8 sessions at 2,048 rows by default; hybrid at 1M on the static pool: 2 sessions at
  1,024 rows by default, 1 session at 2,048 rows with `--concurrency=single`; hybrid at 1M on the elastic pool: 8
  sessions at 2,048 rows by default (2 on thin steps (`--rows=8,6`) and 4 on BATCH from eight rows). The longer list of
  starts, on a development executable, is below. Every other TP4_FITQ count in the release notes, but for the README's
  rows, is the start's own fit, computed without a card.
- **TP4_FITQ's programs in the README's rows:** one user with `--concurrency=single` ran thin steps on a program of six
  rows beside the one of eight (`--rows=8,6`) on both maps, each T=0 text of MIA's three prompts equal to
  v0.0.17-beta's; the default starts at 1M and 64K ran BATCH from eight rows, as in v0.0.17-beta.
- **PP5's 1M gates**, original weights, 6 sessions of 1M with layout L4 (`--focus=decode`'s), v0.0.17-beta's release
  executable in brackets in the same lease: ready in 54 s; a prompt of 1,046,528 tokens, first token after 221.7 (232.4)
  s, then 108.9 (105.5) tok/s; Fraser T=0 at 512K, 10 nonces, 204.2 (202.1) tok/s in the median; one decoder beside a
  cold 54K prompt at the default start, 61.8; 5,003 (65.0; 4,695) tok/s (the decoder; the prompt). T=0 and seeded T=1
  texts equal v0.0.17-beta's, 8 of 8 each (4 of 4 at four streams), and so do the 1M prompt's T=0 text and Fraser's
  fixed-nonce T=0 text.
- **Four 1M prompts at once on PP5**, original weights, the release executable alone, without an error: prefill
  together; then one stream's decode, the mean of the four, 4,728; 75.7 (4,505; 75.2 in v0.0.17-beta's release check, 22
  December) tok/s.
- **Speed:** the README's tables ran on the release executable.

The evidence of the development executables, whose changes are all in the release's source:
- **TP4_FITQ's longer list of starts**, with those that hold other counts or rows than v0.0.17-beta's, ran on a
  development executable (SHA256 `8ff156b315466b212ec9c230d3233d378edbf40b2c7472340f10887277013324`, source `f62c4132`),
  not on the release executable: each of 12 starts held exactly the sessions and rows of the start's fit and answered
  its requests: K3 at 1M on the static pool: 1 session at 2,048 rows with `--session_slots=1`; K3 at 1M on the elastic
  pool: 17 sessions at 1,024 rows with `--concurrency=single`; K3 at 512K on the elastic pool: 24 sessions at 1,024 rows
  with `--concurrency=single`, 17 sessions at 2,048 rows by default; K3 at 512K on the static pool: 4 sessions at 1,024
  rows with `--concurrency=multiple`, 4 sessions at 1,024 rows by default; hybrid at 1M on the elastic pool: 10 sessions
  at 512 rows with `--focus=decode`, 16 sessions at 1,024 rows with `--concurrency=single`, 8 sessions at 2,048 rows by
  default; hybrid at 1M on the static pool: 1 session at 2,048 rows with `--session_slots=1`; hybrid at 512K on the
  elastic pool: 15 sessions at 2,048 rows by default; hybrid at 512K on the static pool: 4 sessions at 1,024 rows with
  `--concurrency=multiple` (8 on thin steps (`--rows=8,6`) and 4 on BATCH from eight rows). It stands for the release:
  between the two sources only these files differ: 3 documents, 4 tests, the version's line in 5 files,
  `generated/engine/cli/cli_knobs.inc` (help text: the figures of `--prefill_mixed_chunks` and the version),
  `generated/models/deepseek_v41_flash/options/ds41f_knobs.inc` (help text of `--dense_staged` and
  `--expert_tile_rows`), `source/engine/cli/cli_run.c` (when a start that runs again prints a remark) and
  `source/engine/runtime/scheduler/scheduler_flights.c` (a cancelled answer ends before the next prompt chunk is taken);
  none of them decides a TP split's sessions, rows, programs or kernels, and in 12 of 12 of its starts both executables
  set the same options.
- **PP5's faster chunks keep the bits:** `--core_row_blocks`, `--expert_tile_rows=256` and `--dense_staged=64` against
  v0.0.17-beta's launches on golden 54 and the 16 long prompts; the card tests on all five cards (the new launches run
  on the CMP cards alone; the RTX PRO 6000 keeps its own).
- **Chunks of a short and a long prompt on PP5:** the last rows of 43 prompts and 791 further rows equal in every bit,
  43 of 43 answers equal; timed runs of 24 prompts of 2,091 tokens, of 869 tokens beside 53,864, of a lone prompt of
  9,673 tokens and of six conversations with and without a prompt of 32,398 tokens (two runs each way, v0.0.17-beta
  beside them), answers equal.
- **The screened head on PP5:** the bound derived twice, independently, and held by tests on both classes of card; the
  same tokens with and without it on 14,400 rows, for one and six streams at T=0 and T=1 and for answers held to a
  schema (39.81 and 40.40 ms a round).
- **The drafts' sharper draw:** 96 prompts, six streams at T=1: 2.036 accepted drafts a round (2.016); 192 of 192
  answers equal.
- **The image queue on PP5:** a picture of 1,006 tokens 3 s behind a prompt of 53,862 tokens, its first token after 4.0
  s (14.0 s) before chunks were mixed and 2.1 s with them; the prompt's after 10.5 s (17.4 s).
- **TP4_FITQ's program of six rows:** logits equal in every bit on golden 54 and the long prompts, both maps; one user
  at 1M (`--session_slots=1`), three runs a kind.
- **TP4_FITQ's exchanges first and one exchange for the nucleus:** the same bits and the same tokens; a cold prompt of
  50,026 tokens on the K3 map 10.28 s (10.72 s).
- **`--decode_lane_hold`:** one and three streams beside a prompt of 53,863 tokens with `--focus=decode`, one run each
  way, answers equal.
- **PP5's 4-bit scale codes:** logits equal in every bit; eight sessions of 1M filled.
- **Session folders:** host tests with folders that send at the close, that are full and that never answer; the folder
  of v0.0.17-beta read by the release executable.
- **The reviews' fixes:** each with a host test that fails without it.
- **TP4_FITQ's session counts:** the fit of 3,744 starts with `--session_slots=max` compared with v0.0.17-beta's on the
  host; three come up with fewer sessions, or with as many and narrower prompt chunks (the notes' limits name them).

Not run on a card: a card that stops answering (host tests with a stand-in), a session folder on a network share (host
tests), `--tp_index_share=2` (host tests), the new defaults of TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX (unqualified on
1214), and the reviews' code fixes beyond their host tests and the release executable's own runs above.

## v0.0.17-beta

The v0.0.17-beta release executable, built from source `e9852cb319f06db08334c790e894b9f02dab4b25`, has SHA256:

```text
bfe7999e39b91f48e73a845badeb6f60bf465f486c66c13e2f0addbf7b85bef3
```

The whole `make check` ran on 22 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at the release source
and passed (every target): 211 native host programs in each of the four builds (v0.0.16-beta's 209), 18 python test
programs, the lints, 1,017 header compilations (1,005), cppcheck and clang-tidy (0 findings), the second model's build
and the audit of 135 CUDA modules (133). A clean `make release` of an export of the release source gave the SHA256
above; the published tree's code is the release source's. The server-profile parser check with the release executable: 7
of 7.

GPU evidence, checkpoint 1214, original weights on PP5 and the two published maps on TP4_FITQ. The gates of the release
executable itself (22 December 2026):
- **PP5's logits** (equal): golden 54 equal to v0.0.16-beta's in every bit (54 cases, 7,969 positions), and 16 long
  prompts of 1,025 to 53,865 tokens equal in every bit, both at the defaults.
- **TP4_FITQ's logits:** on both FITQ maps (K3 and hybrid) every case's logits have the SHA-256 of v0.0.16-beta's
  executable: golden 54: 54 of 54 cases on K3 and 54 of 54 on the hybrid (7969 positions a map), long54even with
  --fitq_prefill_form=0: 54 of 54 and 54 of 54 (6853 positions a map); on the default, INT8 prefill, those of the
  executable whose quality was measured, long54even: 54 of 54 and 54 of 54, long54: 54 of 54 and 54 of 54; all at 32K of
  context with 2,048-row chunks.
- **TP4_FITQ's starts:** every one of 19 starts held the sessions of the host fit and answered its requests; at 1M of
  context K3 on the static pool: the default 2 sessions at 1,024 rows, --concurrency=multiple 2 sessions at 1,024 rows,
  --concurrency=single 1 session at 2,048 rows; K3 on the elastic pool: --concurrency=single 15 sessions at 1,024 rows,
  --concurrency=multiple 8 sessions at 1,024 rows, the default 8 sessions at 2,048 rows; hybrid on the static pool: the
  default 2 sessions at 1,024 rows, --concurrency=multiple 2 sessions at 1,024 rows, --concurrency=single 1 session at
  2,048 rows; hybrid on the elastic pool: --concurrency=single 14 sessions at 1,024 rows, --concurrency=multiple 8
  sessions at 1,024 rows, the default 8 sessions at 1,024 rows.
- **PP5's 1M gates**, original weights, 6 sessions of 1M with layout L4 (`--focus=decode`'s), v0.0.16-beta's release
  executable in brackets in the same lease: ready in 54 s; a prompt of 1,046,528 tokens, first token after 232.8 (259.8)
  s, then 105.6 (105.5) tok/s; Fraser T=0 at 512K, 10 nonces, 199.4 (200.1) tok/s in the median; one decoder beside a
  cold 54K prompt at the default start, 65.2; 4,697 (68.4; 4,063) tok/s (the decoder; the prompt). T=0 and seeded T=1
  texts equal v0.0.16-beta's, 8 of 8 each (4 of 4 at four streams), and so do the 1M prompt's T=0 text and Fraser's
  fixed-nonce T=0 text.
- **Four 1M prompts at once on PP5**, original weights, the release executable alone, without an error: prefill
  together; then one stream's decode, the mean of the four, 4,505; 75.2 (4,030; 77.6 in v0.0.16-beta's release check, 22
  December) tok/s.
- **Speed:** the README's tables ran on the release executable.

The evidence of the development executables, whose changes are all in the release's source:
- **PP5's faster prompts keep the bits:** `--core_softmax_once` and `--index_scan_segments` against v0.0.16-beta's
  kernels on golden 54 and the 16 long prompts; a lone prompt under the shared chunks' rule on 108 long cases, 13,604
  positions, every logit equal.
- **Chunks of several prompts on PP5:** 32 prompts, 35 of the mixed run's 106 chunks held two to six prompts: 32 of 32
  answers equal and no live row of the state differs (174,924 ring rows, 240,505 pool entries and as many keys, 2,752
  checkpoint blocks); 195 of 195 and 173 of 173 answers equal in the timed runs, the second with conversations that go
  on from kept tokens.
- **A prompt's checkpoint on its last step:** 58,976 of 58,976 state blocks and 32 of 32 answers equal to those with the
  pipeline stopped.
- **TP4_FITQ's prefill:** `--fitq_prefill_form=0` equal in every bit before and after the change on 54 of 54 long cases
  (K3).
- **Images:** the encoder's output equal in every bit with and without wide blocks at three sizes on both kinds of card.
- **Session files beside streams:** on PP5 three loads each way of 1.15 and 2.65 GB, on TP4_FITQ (K3) the same method.
- **Look-ups in very long prompts:** 10 vault codes and 60 records at 109,351 and 439,527 tokens, 90 records in two
  texts of 887,429 and 887,447 tokens, on PP5 and both maps, by v0.0.16's code (on TP4_FITQ the prompt products of
  `--fitq_prefill_form=0`; SERVING.md 5.3b).
- **The reviews' fixes:** none in a kernel; each code fix with a host test that fails without it.

Not run on a card: the shutdown fault of v0.0.16-beta itself (reproduced in a host test with a shortened wait), a
session folder on a disk that stops answering (host tests with a file that never answers), the new defaults of TP4_PRO,
TP4_EXL3, TP4_A4NX and PP5_A4NX (unqualified on 1214), and the review's code fixes beyond their host tests and the
release executable's own runs above.

## v0.0.16-beta

The v0.0.16-beta release executable, built from source `e982ee3a49444838e4bc42684dbe67f5397012fb`, has SHA256:

```text
10895067119666726bfa98314f961737816cf7945715db6292c6c9e700217283
```

`make check` ran on 21 and 22 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU). At source `e982ee3a`: 209
native host programs in each of the four builds (v0.0.15-beta's 208) and 18 python test programs passed; the lints and
clang-tidy named bare numbers, a pointer conversion and a private header in two test programs. At `3c745a14`, which
corrects them and adds the 400 answers to docs/USAGE.md, the lints, 1,005 header compilations (1,002), cppcheck and
clang-tidy (0 findings), the second model's build, the audit of 133 CUDA modules (133) and the changed programs (2 of 2,
in each of the four builds) passed. A clean `make release` of an export of the release source gave the SHA256 above; the
published tree's code is the release source's (only documentation and those two test programs differ). The
server-profile parser check with the release executable: 7 of 7.

GPU evidence, checkpoint 1214, original weights on PP5 and the two published maps on TP4_FITQ (20-22 December 2026). The
gates of the release executable itself:
- **PP5's logits** (equal): golden 54 equal to v0.0.15-beta's in every bit (54 cases, 7,969 positions), and 16 long
  prompts of 1,025 to 53,865 tokens equal in every bit to v0.0.15-beta's release executable, both at the defaults.
- **TP4_FITQ's logits** (equal): golden 54 on both maps as v0.0.15-beta's at the same settings (KL 0.014794 on the
  hybrid map, 0.016784 on K3, 7,969 positions), on K3 also at 1M with `--tp_index_share`.
- **TP4_FITQ's start with 8 rows or fewer** (`--wide_rows=0 --session_slots=1`): at 1M on K3, 8 of 8 answered.
- **PP5's 1M gates**, original weights, 6 sessions of 1M with layout L4 (`--focus=decode`'s), v0.0.15-beta's release
  executable in brackets in the same lease: ready in 55 s; a prompt of 1,046,528 tokens, first token after 260.7 (286.3)
  s, then 105.5 (90.3) tok/s; Fraser T=0 at 512K, 10 nonces, 200.0 (186.0) tok/s in the median; one decoder beside a
  cold 54K prompt at the default start, 68.9; 4,064 (71.9; 3,683) tok/s (the decoder; the prompt). T=0 and seeded T=1
  texts equal v0.0.15-beta's, 8 of 8 each (4 of 4 at four streams), and so do the 1M prompt's T=0 text and Fraser's
  fixed-nonce T=0 text.
- **Four 1M prompts at once on PP5**, original weights, the release executable alone, without an error: prefill
  together; decode in all, 4,030; 141.8 (3,659; 134.5 in v0.0.15-beta's release check, 20 December) tok/s.
- **Speed:** the README's tables ran on the release executable.

The evidence of the development executables, whose changes are all in the release's source:
- **TP4_FITQ's short prompts sent again:** 400 of 400 T=0 answers have the text of a serve with `--prefix_reuse=0`: both
  maps, prompts of 24 to 66 tokens and one of 58,715, behind long, short and longer requests, at 1M with one slot and
  with two and at 64K with eight. At 64K (BATCH) every logit is bit-equal; at 1M those that differ were drawn in the
  target head's other form (a step of one row, or beside drafts), at most 2.25 millionths of their size apart.
- **The second release candidate** (the release's source without the short prompts' rule): BATCH steps against thin
  steps on K3, 8 short prompts, texts equal, every logit within 2.09e-6 of its size.
- **The first release candidate** (the release's source without the review's fixes and that rule): PP5's golden 54 and
  the 16 long prompts equal to v0.0.15-beta's in every bit; TP4_FITQ's golden 54 and long54even equal to v0.0.15-beta's
  in every bit on both maps (long54even: 6,853 positions, KL 0.040059 hybrid and 0.047032 K3); BATCH with the experts
  rotated by layer against thin steps at 64K: 24 of 24 texts equal on each map, every logit within 3.26e-6 (hybrid) and
  2.00e-6 (K3) of its size. PP5's new defaults at 6 sessions of 1M against v0.0.15-beta's values, every text the same: a
  cold 54K prompt's first token 11.39 s (12.41 with `--span_core=0 --dense_staged=0`), MIA at one stream 174.1 tok/s and
  48 prompts at six streams 364.0 tok/s in all (160.4 and 343.7 with `--draft_round_steps=1
  --draft_quantized_embedding=0 --draft_quantized_head=0`).
- **Serving:** held calls, 204 forced answers on PP5 and TP4_FITQ K3, none misfit; the Messages API with Claude Code, 3
  of 3 client tasks; shared beginnings on PP5 and K3, texts equal with and without; `--queue_overtakes` and
  `--prefix_reuse_tokens` on K3 (a 58,715-token prompt's cold text after either request); PP5's repeats at
  `--prefix_reuse_tokens=0` and 64, 15 pairs of texts equal; Engram's step reads from disk on K3, texts equal.
- **The review's fixes:** each with host tests that fail without it.

Not run on a card: the review's serving, held-call and host-copy fixes beyond their host tests and the serving runs
above; `--session_host_copy` beside `--tp_pipeline_overlap=1`; PP5_A4NX's new defaults (no 1214 map exists).

## v0.0.15-beta

The v0.0.15-beta release executable, built from source `9806971d17e8cf96a94d101b3e4658ac93dd3ce1`, has SHA256:

```text
7030b8b1c83a159b5e78862db660f0b6d702442bcaa2a32a861b419b868b361b
```

Every part of `make check` passed on 20 December 2026 (`env -i`, `HOME` an empty folder, no visible GPU) at source
`9806971d`: 208 native host programs in each of the four builds (v0.0.14-beta's 198), 1,002 header
compilations (954) and 133 CUDA modules (127). A clean `make release` of an export of the release
source gave the SHA256 above; the published tree's code is the release source's (only documentation differs). The
server-profile parser check with the release executable: 7 of 7.

GPU evidence, checkpoint 1214, original weights on PP5 and the two published maps on TP4_FITQ (19-20 December
2026). The gates of the release executable itself:
- **PP5, 6 sessions of 1M** (the same command as v0.0.14-beta's release executable, with v0.0.15-beta's own draft
  settings): ready in 54 s; the 1M prompt's first token after 286.1 s (v0.0.14-beta 285.8), then 90.5 tok/s (89.9); Fraser at 512K 185.8 tok/s in the median (174.5); T=0 texts 8 of 8 and seeded T=1 texts 8 of 8 equal to v0.0.14-beta's, the 1M and Fraser texts too; every endpoint answers.
- **PP5, four prompts of 1M at once:** 4 of 4 completed without an error, first tokens after 1,139.5 to 1,144.0 s (prefill together 3,659 tok/s; v0.0.14-beta's release check 3,681), then 134.5 tok/s in all (131.9); the first prompt's text equals its lone run's.
- **PP5's logits:** golden 54 equal to v0.0.14-beta's in every bit (54 cases, 7,969 positions).
- **TP4_FITQ's default 1M start on both maps:** ready in 54 s each, one session, every endpoint answers.
- **TP4_FITQ's logits:** golden 54 on both maps equal in every bit to the development executable's whose scores
  GOLDEN_METRICS.md gives, and those are golden 435's scores on the same 54 cases; long54even on the hybrid map: the
  same score at all 6,853 positions (KL 0.040059, 6 of 3,963 confident flips).
- **Answers held to a JSON format:** 480 of 480 fit on PP5 (400 by schema, 80 any object) and 200 of 200
  by schema on the K3 map, at T=0 and 1, with and without reasoning; three answers token for token the same with and
  without `json_object` on both splits. Beside a request that leaves its format often, three other streams keep their
  texts: on PP5 those of the streams alone, on the K3 map those beside the same request without a format at
  the same kept tokens.

The evidence of the development executables, whose changes are all in the release's source:
- **The long-prompt fix of the TP4 map splits:** the corrected pool kernel against the serial reference on every capture
  behind a prompt of more than 6,381 tokens: 5 of 5 equal on K3 and 12 of 12 on the hybrid map (13 of 13 with its
  6,380-token capture); the old kernel differs at every even length above 6,381 tokens. Long golden prompts with odd
  lengths (long54, 6,751 positions): KL 0.041508 on the hybrid map and 0.048378 on K3, 7 of 3,885 confident flips on
  each; with even lengths (long54even, 6,853 positions): 0.040059 and 0.047032, 6 and 9 of 3,963. The hybrid map at
  v0.0.14-beta's start with and without the fix: every logit equal for the 28 even prompts of at most 4,646 tokens, all
  3,269 positions changed for the 26 above 6,381 (KL 0.0068 between the two).
- **PP5 logits:** golden 54 equal to v0.0.14-beta's in every bit (54 cases, 7,969 positions), long54 54 of 54, and 13
  captures over eight lengths of 6,380 to 50,026 tokens (the five even lengths above 6,381 twice), 13 of 13 (3,328
  positions).
- **Quality:** golden 435 on both maps and on PP5 in [GOLDEN_METRICS.md](models/deepseek_v41_flash/results/GOLDEN_METRICS.md).
- **Speed:** the README's tables ran on the release executable.

Not run on a card: the corrected kernel on a map of TP4_EXL3 or TP4_A4NX (no 1214 map exists; its card test and the
shared code stand for them), `--head_screen=1` and `--draft_quantized_head=1` in a live serve.

## v0.0.14-beta

The v0.0.14-beta release executable, built from source `a424ceec35883a3ca7b8998adfc56c79c5fe22dc`, has SHA256:

```text
764ccbe3d61976a13ca5964f9640c520f34445cefd7cae2ccd35a4ad048faa9e
```

Since v0.0.13-beta's release source the engine code changes in the prompt front end alone (`ds41f_chat_template.c`
and `.h`: grounding markers in an assistant's text are control tokens) and in the version string; the rest is tools,
tests and documentation. Every part of `make check` passed on 15 December 2026 (`env -i`, `HOME` an empty folder, no
visible GPU) at source `d29ad66f`: 198 native host programs in each of the four builds, 954 header compilations and
127 CUDA modules, as v0.0.13-beta. Its tree differs from the release source's only in two Python tools and their tests
(`fitq_ldlq.py` and `golden_capture_score.py`, after the review); at the release source `make lint` and `make
python_tests` passed again. A clean `make release` of an export of the release source gave the SHA256 above, and the
published tree's code is the release source's (only documentation differs). The card tests were not run again: the
kernel code is v0.0.13-beta's. The server-profile parser check with the release executable: 7 of 7 (the five arrays
without data paths, and the two 1214 arrays with the folder missing; the runs over prepared 1017 maps are not
repeated).

The MIA rows (structured, code and prose answers at one and four streams) ran on the release executable `764ccbe3` on
15 December 2026, v0.0.13-beta's release executable in brackets in the same lease: the same texts. The other GPU
evidence ran on the executable `ec753bc6` (sources `031a8e98` to `464b51ed`), whose code is the release's: it differs
from the release executable only in its GNU build ID and the two version digits (22 bytes of 102,101,280). It ran
against v0.0.13-beta's release executable on the same command in the same leases, on checkpoint 1214 (14-15 December
2026):
- **PP5, 6 sessions of 1M:** ready in 235 s; T=0 texts 8 of 8 equal and seeded T=1 (top_p 1) texts 8 of 8 equal (4 of
  4 at four streams); a 1,046,528-token prompt's T=0 text equal, its first token after 284.0 s (v0.0.13-beta 283.9)
  and decode after it 89.7 tok/s (89.8); four 1M prompts at once, 4 of 4 complete, prefilled together at 3,681 tok/s
  and decoded at 131.9 tok/s in all; the Fraser prompt at 512K (fixed nonce) T=0 text equal, median 170.5 tok/s over
  random nonces (175.8; the gap follows the tokens a step over those nonces, 4.43 against 4.55).
- **PP5, the `original_1214` profile:** 12 of 12 smoke requests, every answer v0.0.13-beta's (the tool-call IDs aside).
- **TP4_FITQ on the published 1214 hybrid map:** 11 of 11 text smoke requests on both executables; an image request
  gets HTTP 500 on every TP split.
- The 1214 quality scores came after the release: [GOLDEN_METRICS.md](models/deepseek_v41_flash/results/GOLDEN_METRICS.md).

## v0.0.13-beta

The text below is v0.0.13-beta's, whose GPU evidence is checkpoint 1017's.

The reference platform is Linux x86-64, CUDA 13.5 V13.5.37, GCC 14.2.0 and GNU Make 4.4.1. The engine targets the GPU
configurations in [README](../README.md). The v0.0.13-beta release executable, built from source
`519227b876b268abc206d9ac9838c420af19131d`, has SHA256:

```text
54a8abafa4270465988b480b4382068726bc5806d75b7ecf5a2600e1fdcc19cf
```

A fresh checkout of that source runs the [BUILD.md](../BUILD.md) commands and every part of `make check` with an empty
environment (`HOME` an empty folder) and no visible GPU. At the release source every part of `make check` passed on 14
December 2026 (`env -i`, no visible GPU), and a clean `make release` of an export of the release source gave the SHA256
above; the published source's code is the release source's (only documentation differs). It compiles 127 CUDA modules of
the release kernel set (64 for sm_80 and 63 for sm_120a, no warning; the same as v0.0.12-beta) and runs 198 native host
programs in each of the four builds (v0.0.12-beta's 196, and the step pool and engine pool tests) and 954 header
compilations (318 headers in the release, debug and profile builds; the same as v0.0.12-beta). The card tests number 77
programs (the same as v0.0.12-beta). The encoders' libraries (`make encoders`) are not part of the release executable.
Host tests use loopback fixtures; no model is loaded.

The release executable's own checks are the release notes' Release check, run on 14 December 2026: every part of `make
check` at the release source; the release executable from a clean export of the release source (its parent source
`1ade694c` built the same file); the server-profile parser check (8 of 8); the golden release54 identity at 6 rows
against v0.0.12-beta's release executable on six GPU splits, 54 of 54 cases equal on each of PP5, TP4_PRO, TP4_EXL3,
TP4_A4NX, PP5_A4NX and TP4_FITQ (TP4_FITQ at v0.0.12-beta's own fit, `--context_tokens=524288 --wide_rows=1024`); the
live request matrix L1-L7 on build `3f8b7ac0`, whose kernel code is the release's (the T=0 and seeded T=1 texts equal to
v0.0.12-beta's, 4 of 4 each, on PP5, TP4_EXL3, TP4_A4NX and TP4_FITQ, TP4_FITQ's on the v3 and rf03 maps against
v0.0.12-beta at its own 512K fit; TP4_PRO's too, against v0.0.12-beta's in a later lease the same day). No speed run
used the release executable itself. The README's v0.0.13-beta rows, TP4_FITQ's, ran on build `3f8b7ac0`, with
v0.0.12-beta's release executable at its own 512K fit in brackets (1 session, `--wide_rows=1024`; its fill brackets at
522,240 tokens), measured the same day with the same client and commands, and its vLLM column on 12 and 13 December
2026. The README's other measurement rows are earlier releases', each section naming its build: v0.0.12-beta's PP5 table
(12 December 2026) and v0.0.11-beta's measurement, benchmark and Fraser tables (8 December 2026, v0.0.10-beta in
brackets); its session counts for TP4_A4NX and TP4_FITQ are v0.0.13-beta's startup fits (14 December 2026; TP4_A4NX's
command resolves to 5 sessions against 4 on v0.0.12-beta). The release notes' Measured section holds the other splits'
v0.0.13-beta runs. The 1M rows use one fixed text, one run each: repeats of that text decode within 0.3 % (TP4_A4NX, 14
December 2026), while a different text or knob set changes the tokens a round and so the decode rate (TP4_A4NX: 126.8 to
135.8 tok/s over four texts). The FITQ kernel and quality rows of the release notes and
[FITQ_STATUS.md](models/deepseek_v41_flash/results/FITQ_STATUS.md) ran in R&D on builds of the release branch's
development line (the kernel board on source `9b862940`, whose kernel code is the release's), each named there; they
stand for the code they measured.

The v0.0.12-beta record is kept as history. Its release executable, built from source
`8b4d8a74aff8d86ab59c7e03980b33a5f31f5a52`, has SHA256:

```text
1cdf50c68c9b8968d7c9e523b40ecb47f4066f712a3757c463218a06fd8d485e
```

A fresh checkout of that source runs the [BUILD.md](../BUILD.md) commands and every part of `make check` with an empty
environment (`HOME` an empty folder) and no visible GPU. At the release source with the release documentation every
part passed, and a clean `make release` of an export of the release source gives the SHA256 above. It compiles 127
CUDA modules of the release kernel set (64 for sm_80 and 63 for sm_120a, no warning; v0.0.11-beta's 124, and the
mixed-width layers' expert-group module for both classes and tensor-core keep-pairs module for sm_80) and runs 196
native host programs in each of the four builds (v0.0.11-beta's 192, and the bitmap, VP8 and WebP image tests and the
mixed-width test) and 954 header compilations (318 headers in the release, debug and profile builds; v0.0.11-beta's
933); no tracked file changes. The card tests number 77 programs (v0.0.11-beta's 76, and the tensor-core MoE expert
groups test). The encoders' libraries (`make encoders`) are not part of the release executable. Host tests use loopback
fixtures; no model is loaded.

The release executable's own checks are the release notes' Release check, each run on the release executable or its
build tree on 12 December 2026: every part of `make check`, the same executable from a clean export of the source
(equal), the server-profile parser check (8 of 8), the card tests' release share (77 of 77 programs exit 0; on the
candidate before the review's fixes the release, profile and debug shares, 77 of 77 each, and 26 compute-sanitizer pairs
with no error), the live request matrix (78 of 78), the service start and Fraser's bench. The README's v0.0.12-beta
columns ran on the release executable, with v0.0.11-beta's release executable in brackets, measured the same day with
the same client and commands; the MIA texts are equal to v0.0.11-beta's, 33 of 33 on PP5 and on each TP4_FITQ serve.
Single long-context decode runs vary by up to about 20 % (each prompt carries a fresh nonce). The FITQ kernel and
quality rows of the release notes and [FITQ_STATUS.md](models/deepseek_v41_flash/results/FITQ_STATUS.md) ran in R&D on
builds of the release branch's development line (the kernel board on source `ea49bf6d`), each named there; they stand
for the code they measured.

The v0.0.11-beta record is kept as history. Its release executable, built from source
`8c2ea295124957f6f73c74ac45b0e001a61a1a95`, has SHA256:

```text
162a65eab0ef457fc224db42ffcc020041c2b6ab1e11a14992fd18323ed866ac
```

A fresh checkout of that source runs the [BUILD.md](../BUILD.md) commands and every part of `make check` with an empty
environment (`HOME` an empty folder) and no visible GPU. At `4b66bf2a`, the release source without its version,
help-text and review commits, every part passed, 19 of 19 steps with none skipped; at `283fcb7b` and again at the
release source the lint (the help and axes generators included), header check, release, debug and profile host suites,
python tests, cppcheck and clang-tidy ran again and passed, and at the release source a rebuild afterwards compiled
nothing. It compiles 124 CUDA modules of the release kernel set (62 each for sm_80 and sm_120a, no warning;
v0.0.10-beta's 122) and runs 192 native host programs in each of the four builds (v0.0.10-beta's 184, the FITQ code
test, the capture-score test and the six encoders' CPU-reference tests) and 933 header compilations (311 headers in the
release, debug and profile builds; v0.0.10-beta's 876); no tracked file changes. The card tests number 76 programs
(v0.0.10-beta's 63, the one-pass sampler's two, the capture scores', three tensor-core MoE tests (FITQ, the full
intermediate, the split entries) and the encoders' seven, each holding a card search to its CPU reference). The
encoders' libraries (`make encoders`) are not part of the release executable. Host tests use loopback fixtures; no model
is loaded.

The release executable's own checks are the release notes' Release check: every part of `make check`, the same
executable from a clean export of the source (equal), the server-profile parser check (8 of 8) and a GPU run on it
(`--placement=pp5_a4nx` refuses `--exl3_tc_form=2` and `=3` while parsing, form 1 parses; the three cold replays equal;
TP4_A4NX C1 texts 8 of 8 equal to 857e4e81's). The gates ran on executable 857e4e81 (source `283fcb7b`), whose hot path
is text-identical to the release executable 162a65ea (P-asm: 847 functions each, 843 identical, the 4 that differ being
option and refusal code; the knob catalogues and usage lines differ as data): P-asm against v0.0.10-beta's release
executable (544 of the 827 shared functions identical; of the hot set, 51 differ in struct field offsets and one in
padding alone), the release build's card-test share (76 of 76 programs), the golden set on PP5 at L4 and on the fast
tier (54 of 54 each, equal to v0.0.10-beta's records), identity on PP5, TP4_PRO, TP4_EXL3 and TP4_A4NX against
v0.0.10-beta's release executable (every request equal), and PP5 at 1M. PP5's 1M decode was measured in one lease
against v0.0.10-beta's release executable, two runs of each in mirrored order (89.5 against 90.1 tok/s): single runs of
one executable vary by about ±1.2 % there. The four 1M prompts' row is one run of each executable, on 8 and 7 December
(decode 248.8 against 260.9 tok/s, 256 tokens a session; v0.0.9-beta's release executable gave 266.8 and 285.8 tok/s on
that test on two days). The release notes' other measured rows ran in R&D on builds of the release branch's development
line (5-7 December 2026), each named so; they stand for the code they measured, not for the release executable.

The v0.0.10-beta record is kept as history. Its release executable, built from source
`f4d79d13d47e49d1c5f685193c662a03a7f47648`, has SHA256:

```text
07c85f5ea2c1b43ca199298c9ea8ee287fc98ce854f44f1314e333159ce99bb2
```

A fresh checkout of that source runs the [BUILD.md](../BUILD.md) commands and every part of `make check` with an empty
environment (`HOME` an empty folder) and no visible GPU. It compiles all 122 CUDA modules of the release kernel set
(61 for each target class), whose 122 assembler reports hold no warning, runs 184 native host programs
in each of the four builds and 876 header compilations, and its executable has the SHA256 above; no tracked file
changes. Host tests use loopback fixtures; no model is loaded.

The release source is the pre-fix source below (`7d46f800`) with the two thin TP fixes of 7 December 2026, their help
texts and tests: a TP split that runs segments eager (`--step_graphs=0`, or a card whose step graphs filled) starts a
launch thread a card, and a TP split's THIN serve of several sessions keeps prompt chunks out of its decode steps
(`--prefill_prompt_chunks=1`). The release executable's own checks, on 7 December 2026, are the release notes' Release
check: every part of `make check` (11 of 11), the same executable from two trees, the release build's card tests (63 of
63), the golden set on PP5 (54 of 54 at L4 and on the fast tier), identity on PP5, TP4_PRO, TP4_EXL3 and TP4_A4NX, and
PP5 at 1M.

The release notes' measured rows ran on two earlier executables of the release branch, except the thin TP cost rows,
which ran in R&D on 7 December 2026 on an executable of the later development line. Every identity row of 2 December
2026 (22:41-22:56 UTC), the staggered thin TP rows of 7 December 2026 and every speed row that runs BATCH (3 December
2026) ran on the pre-fix executable (SHA256 `abdc78369ec28a46c8e2dcea5ae8e113ff63a11b5c7ed7646159c0b58e233133`, source
`7d46f800e5d7e43d231d56bccc368ecff8663cbd`): TP4_A4NX's four 1M prompts and its documented command at 65,536 x 8, the
documented TP4_EXL3 command (BATCH by its explicit knobs, with the turns order `--prefill_order=0`), short prompts
arriving into a long one and prompts arriving into a nearly finished one, v0.0.9-beta's release executable beside the
TP4_EXL3 rows. The PP5 rows (1M, the fast tier, `--concurrency=multiple`, four 1M prompts, Fraser at 512K and the
documented PP5 command) and TP4_EXL3's 1M row ran on 2 December 2026 on the branch's earlier executable (SHA256 prefix
`cc50b71f`, source `dfb94b3a`), and they stand for the release: the commits after it change the prefill tie band, which
only the shortest-first orders 2 and 3 (BATCH's) read, while PP5's recipes and TP4_EXL3's thin steps run orders below 2;
the BATCH fit oracle's answer to a set the command's knobs refuse, which none of those serves meets; the help text and
tests; and the two thin TP fixes, which act on TP splits alone: TP4_EXL3 at 1M serves one session, and on the release
executable it starts with its measured run's step graphs, none full (no launch thread), and its measured request, served
cold, gives the same 2,048 tokens. Between the two executables, of 839 functions 21 are identical as text, 816 differ in
addresses alone and two in code: `prompt_head` (the band) and `main` (the fit oracle's child, into which `oracle_fork`
is inlined); every kernel function, 1,136 in the 122 release modules and the same in the checked modules, has the same
SASS. On the pre-fix executable, prompts arriving into a nearly finished one no longer wait for a fresh prompt of its
whole length: on TP4_A4NX at 1M a 1,022,968-token prompt with 39,928 tokens left gives its first token 20.1 s after a
second of its length and a 45,687-token prompt arrive, the short one 24.8 s (the earlier executable 25.8 and 37.9 s,
after 55,296 of the second long prompt's tokens); on TP4_EXL3 at 65,536 x 8 with 5,357 left, 2.5 s and 5.5 s (5.4 and
8.8 s). A TP4_EXL3 serve whose knobs refuse the BATCH set (`--prefix_reuse_exact=1` or `--session_fork=1` at 8 sessions,
with `--prefill_first=1`) prints `BATCH holds 0 (its fit oracle, 0 at --wide_rows=2048), under its floor of 8: thin
steps, no rerun` and serves after one start, where the earlier executable printed the oracle child's refusal and ran the
command three times. The card tests of the release build ran at `7d46f800`, 63 of 63.

The release source includes a test-only fix of two card tests' job tables: at the branch's commits before it, the debug
build's `ds41f_exl3_tc_forms_card_test` stops on an AddressSanitizer read one record past a full job table (on the slabs
of this release's A4NX cases; the engine is unaffected), so those commits fail the debug card test run. P-asm, the
hot-path assembly comparison of the 2-3 December release check, between v0.0.9-beta's release executable (`df0a13c1`)
and the pre-fix executable: 867 and 827 functions; 483 identical instruction by instruction, 326 differ, 58 only in
v0.0.9-beta and 18 only in the pre-fix executable. Of the hot set and its closure (11 roots, 69 functions),
`card_worker`, `encoder_image_admitted` and `encoder_session_write` are identical, and the 37 names that differ, 38
functions (two static functions are named `file_read`), are named, each by the class of its difference (an objdump
comparison after normalising): in layout alone (alignment padding, nops, label shifts and `endbr64` placement), 14:
`batch_gather`, `block_read`, `card_tables`, `copy_choose`, `engram_step_issue`, the model source's `file_read`,
`segments_enqueue`, `step_finish`, `step_hand_off_copies`, `step_mirror_ranges`, `step_mirror_sync`, `step_result_take`,
`step_row_ids` and `storage_flight_submit`; in field offsets alone, 18: `chunk_rows_of`, `command_finished`,
`cone_planned`, `decoding_owner`, `encoder_image_prepare`, `engine_draft_depths`, `engine_event_queued`,
`engine_flight_landed`, `engine_live_publish`, `engine_live_step`, `full_flight_taken`, `lookup_drafted`,
`next_chunk_rows`, `prompt_chunk_ready`, `sampler_ready`, `session_draft_seen`, `stepping_thread` and
`wide_flight_taken`: every displacement moves by 8 bytes and each command's record from 5,176 to 5,184 bytes (the prompt
tie band's turn, `command_cursor.head_chunk_turn`, and the scheduler's `head_chunk_turns`), and
`encoder_image_prepare`'s by 168 (the plan's EXL3 codebook per layer); in offsets and register allocation, 1:
`step_run_entry`; in instruction order and registers with their sources unchanged, 2: `step_submit` and
`step_rows_check`; and by intended code, 3: `prompt_head` and `flight_taken_off` (the scheduler's prompt tie band and
BATCH's session count) and the EXL3 descriptor's `file_read` (startup only). The kernel modules: every function of
v0.0.9-beta's 122 release modules (869) has the same SASS in the pre-fix executable's, instruction for instruction; the
267 new functions are the A4NX entries (thin chain, products, wide products, tensor-core MoE and its prefill form, at 2,
2.5 and 3 bits), the INT8 operand forms and the FP4 pool records' entries. The release executable against the pre-fix
executable: 827 and 829 functions; 790 identical instruction by instruction, 37 differ and 2 appear only in the release
executable (`step_launchers_start`, which starts the launch threads, and `server_close`, both unchanged in source and
inlined in the pre-fix executable). Of the hot set, `stepping_thread`, `flight_taken_off`, `full_flight_taken`,
`wide_flight_taken`, `engine_flight_landed` and the encoder image functions are identical; `card_worker` differs in
alignment padding alone, `card_tables` in its entry `endbr64` and the padding after it, and `step_submit`, its source
unchanged, in register allocation, instruction order and branch layout (one `vzeroupper` moves past a call).

The v0.0.9-beta record is kept as history. Its executable, built from source
`587896d9a3560c479ee797d009fc86461a7cbf6b` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
df0a13c1c11a7f296e243aa6d4e179808fcb094ad54875f8a6995ae6846f9276
```

A fresh checkout of that source ran every part of `make check` with an empty environment and no visible GPU: it
compiled all 122 CUDA modules, whose 122 assembler reports held no warning, ran 182 native host programs in each of the
four builds and 876 header compilations. `reuse lint` 5.0.2 reports its snapshot compliant: 1271 of 1271 files (its
record here gave 1268, v0.0.8-alpha's snapshot's count, unchanged; corrected on 2 Dec 2026).

The v0.0.8-alpha record is kept as history. Its executable, built from source
`e4cd84e9e543c936a1ca12bd90fd817664d0bdaa` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
b35b97686d5e4ababf54703688332960c011e0ce08b7b2b0719891617bf9337f
```

Its clean build of a `git archive` export compiled all 122 CUDA modules, whose 122 assembler
reports held no warning, ran 182 native host programs and 876 header compilations.

The v0.0.7-alpha record is kept as history. Its executable, built from source
`440bba129eb83e62dcb12d97c5296bf7cd1e70ff` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
ce55b8f898dc077bb201d0ca33b1300db1c7a680ed0f843de2bea0a7e0d7ff13
```

Its clean build compiled all 119 CUDA modules, whose 119 assembler reports held no warning,
ran 165 native host programs and 723 header compilations.

The v0.0.6-alpha record is kept as history. Its executable, built from source
`5047a717778210bd09277902b8d2bff895572d9b` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
ec209bdc264b611fafa3e9c7622260e7a1ceee7ab21dc12a83646aed809d3d6a
```

Its clean build compiled all 119 CUDA modules, whose 119 assembler reports held no warning,
ran 165 native host programs and 681 header compilations.

The v0.0.5-alpha record is kept as history. Its executable, built from source
`d208e0150c639f4412e0b508618a073ccef29383` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
ff47580be4694b7050964c4c57e2df1d0882be345b6b93ca3b700671784793b0
```

Its clean build compiled all 119 CUDA modules, whose 119 assembler reports held no warning,
ran 164 native host programs and 684 header compilations.

The v0.0.4-alpha record is kept as history. Its executable, built from source
`6ecf1bb3e8b5e2abc57d8de3a90d9d6b064f8584` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
15abb30da13582cd5a9b004014654b02b2da4d508001d049a932667f55458e49
```

Its clean build compiled all 119 CUDA modules, whose 119 assembler reports held no warning,
ran 163 native host programs and 684 header compilations.

The v0.0.3-alpha record is kept as history. Its executable, built from source
`f57d81375a8830db16925e42740aae1fe0773e90` with CUDA 13.5 V13.5.37, GCC 14.2.0 and
GNU Make 4.4.1, has SHA256:

```text
2afdfc7138b74baa94f9bfe9f426d188e6af1be8e6729230e6c4f21f070d317b
```

Its clean build compiled all 119 CUDA modules, whose 119 assembler reports held no warning,
ran 157 native host programs and 675 header compilations.

The v0.0.2-alpha record is kept as history. Its executable, built with CUDA 13.4
V13.4.92, GCC 15.2.0 and GNU Make 4.4.1, has SHA256:

```text
acdf429da22ae7a39504b897106e8cd56a22c3661bf086f60b5458ba5313f2af
```

Its clean source verification compiled all 117 CUDA modules, checked all 117 reports
for warnings, ran 125 native host programs and 594 header compilations, audited
release instrumentation, and compared module and executable hashes. Source
hashes were checked before and after. These checks used an isolated Linux tree,
empty HOME, private networking and no GPU device nodes. Host tests used private
loopback fixtures; no model was loaded. The separate optional instrumentation
audits use the source programs in `tools/check/`.

v0.0.13-beta is published as one source snapshot commit, tagged `v0.0.13-beta`, on top of the v0.0.12-beta snapshot. Its
tree is release source `519227b876b268abc206d9ac9838c420af19131d` with this record and the other documentation changed
(README.md, RELEASE_NOTES.md, BUILD.md, INSTALL.md, docs/USAGE.md, docs/VALIDATION.md and, under
docs/models/deepseek_v41_flash/, MODEL_DATA.md, SERVER_PROFILES.md, SERVER_PROFILE_COMMANDS.json, SERVING.md and
results/FITQ_STATUS.md). The BUILD.md commands read none of the documentation, so a build of the snapshot gives the
release executable above.

v0.0.12-beta is published as one source snapshot commit, tagged `v0.0.12-beta`, on top of the v0.0.11-beta snapshot.
Its tree is release source `8b4d8a74aff8d86ab59c7e03980b33a5f31f5a52` with this record and the other documentation
changed (the release notes, README, BUILD, INSTALL, USAGE, the serving and FITQ pages and the parser-check data). The
BUILD.md commands read none of these files, so a build of the snapshot gives the release executable above.

v0.0.11-beta was published as one source snapshot commit, tagged `v0.0.11-beta`, on top of the v0.0.10-beta snapshot.
Its tree is release source `8c2ea295124957f6f73c74ac45b0e001a61a1a95` with this record and the other documentation
changed. The BUILD.md commands read none of these files, so a build of the snapshot gives the release executable above.

v0.0.10-beta was published as one source snapshot commit, tagged `v0.0.10-beta`, on top of the v0.0.9-beta snapshot.
Its tree is release source `f4d79d13d47e49d1c5f685193c662a03a7f47648` with this record and the other documentation (the
release notes, README, BUILD, INSTALL, USAGE and the server-profile and comparison pages) and the parser-check data
`docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json` changed. The BUILD.md commands read none of these files,
so a build of the snapshot gives the release executable above.

v0.0.9-beta was published as one source snapshot commit, tagged `v0.0.9-beta`, on top of
the v0.0.8-alpha snapshot. Its tree is release source `587896d9a3560c479ee797d009fc86461a7cbf6b` with its record and
the other documentation (the release notes, README, BUILD, INSTALL, USAGE and the
server-profile, serving and comparison pages) and the parser-check data
`docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json` changed. The BUILD.md
commands read none of these files, so a build of the snapshot had the same inputs, and its
executable was v0.0.9-beta's above.

v0.0.8-alpha was published as one source snapshot commit, tagged `v0.0.8-alpha`,
on top of the v0.0.7-alpha snapshot. Its tree is release source
`e4cd84e9e543c936a1ca12bd90fd817664d0bdaa` with its record and the other documentation (the
release notes, BUILD, INSTALL, CONTRIBUTING, DEVELOPMENT, USAGE, ANTHROPIC_MESSAGES and the
server-profile and serving pages) and the parser-check data
`docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json` changed. The BUILD.md
commands read none of these files, so a build of the snapshot had the same inputs, and its
executable was v0.0.8-alpha's above.

v0.0.7-alpha was published as one source snapshot commit, tagged `v0.0.7-alpha`,
on top of the v0.0.6-alpha snapshot. Its tree is release source
`440bba129eb83e62dcb12d97c5296bf7cd1e70ff` with its record and the other documentation (the
release notes, BUILD, INSTALL, USAGE, the server-profile page and the benchmark page) and the parser-check data
`docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json` changed. The BUILD.md
commands read none of these files, so a build of the snapshot had the same inputs, and its
executable was v0.0.7-alpha's above.

v0.0.6-alpha was published as one source snapshot commit, tagged `v0.0.6-alpha`,
on top of the v0.0.5-alpha snapshot. Its tree is release source
`5047a717778210bd09277902b8d2bff895572d9b` with its record and the other documentation (the
release notes, BUILD, INSTALL, USAGE and the server-profile page) and the parser-check data
`docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json` changed. The BUILD.md
commands read none of these files, so a build of the snapshot had the same inputs, and its
executable was v0.0.6-alpha's above.

v0.0.5-alpha was published as one source snapshot commit, tagged `v0.0.5-alpha`,
on top of the v0.0.4-alpha snapshot. Its tree is release source
`d208e0150c639f4412e0b508618a073ccef29383` with its record and the other documentation (the
release notes, the golden metrics page, README, BUILD, INSTALL, USAGE and the server-profile
page) and the parser-check data `docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json` changed. The BUILD.md
commands read none of these files, so a build of the snapshot had the same inputs, and its
executable was v0.0.5-alpha's above.

v0.0.4-alpha was published as one source snapshot commit, tagged `v0.0.4-alpha`,
on top of the v0.0.3-alpha snapshot, as v0.0.3-alpha was on v0.0.2-alpha's. Its tree is
release source `6ecf1bb3e8b5e2abc57d8de3a90d9d6b064f8584` with its record, the other
documentation, the parser-check data `docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json`, `REUSE.toml`,
one licence text's file name (`LICENSES/GPL-2.0.txt` becomes `LICENSES/GPL-2.0-only.txt`,
the same text) and `tools/models/deepseek_v41_flash/model_data.sh` (the descriptor it writes beside the EXL3 map
records the quality `established`) changed. The BUILD.md commands read none of these
files: `tools/models/deepseek_v41_flash/model_data.sh` prepares model data and is no build input. A build of the
snapshot had the same inputs, and its executable was v0.0.4-alpha's above. The
v0.0.3-alpha snapshot was release source `f57d813` with its record, the other
documentation, the parser-check data `docs/models/deepseek_v41_flash/SERVER_PROFILE_COMMANDS.json`, two licence
texts (`LICENSES/Apache-2.0.txt` and `LICENSES/GPL-2.0.txt`, added), `REUSE.toml`, one
metrics data file (`tools/metrics/vllm_dashboard_queries.json`), six receipt paths of
the axis route baseline (`tools/models/deepseek_v41_flash/cli/axes_route_baseline.json`) and one entry of the
layout lint (`tools/check/layout_lint.py`) changed.
For v0.0.2-alpha, the accompanying public-package manifest recorded the
exact publication commit, archive/file hashes and actual verification result, with
curated proof counts rather than workstation paths, process identities or private
logs.

[Benchmark methods](models/deepseek_v41_flash/results/BENCHMARKS.md), the [full matrix](models/deepseek_v41_flash/results/COMPARISON_MATRIX.md)
and [result data](models/deepseek_v41_flash/results/RESULTS_6NOV.json) distinguish source findings, parser
checks, allocation readiness, functional tests, numerical comparison and
performance. Failed identity and unqualified cleanup rates are withheld. Q
snapshot timings with CPU overlap are not published as performance results.
Pi runs remain unrun. The golden scores of all 435 cases (18 Nov 2026) and the historical
measured quality subset, with its own scope, are in [GOLDEN_METRICS.md](models/deepseek_v41_flash/results/GOLDEN_METRICS.md).

Every shipped file states its copyright and licence, in its own header or through
`REUSE.toml` (strict-format data and deliberately malformed test fixtures through
`REUSE.toml` alone), and every licence text is in `LICENSES/`. `reuse lint` 5.0.2
reports the tree compliant with version 3.3 of the REUSE Specification: 1278 of
1278 files with copyright and licence information; the licences AGPL-3.0-or-later,
Apache-2.0 and GPL-2.0-only used; none missing, unused or deprecated. The two
third-party files keep their own: the Linux kernel's `.clang-format` (GPL-2.0-only,
its header verbatim) and the vLLM dashboard's queries (Apache-2.0). The original
license and required author attribution are preserved. The published repository
holds the source snapshots only; development history, notebooks and operator logs
stay outside it. Source revision identifiers (such as `6ecf1bb`, `f57d813`,
`288fa1e`, `84858e7`, `ab815b6` and `6b9e276`) are reproducibility references to that
development history and are not in the published repository.
