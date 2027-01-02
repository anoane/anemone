<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Persistent storage tuning and replica policy

## Copies of a model

Use `anemone replicas` to spread reads across local drives. Start with the inventory and a plan.
Replace the example paths with your pack, FITQ 2.0 folder and a **mount point** from the list.
The commands below scope each change to that drive. A plan writes nothing.

```sh
PACK=/srv/model.anemone
DRIVE=/mnt/second
anemone replicas list
anemone replicas list "$PACK" --drives="$DRIVE" --json=1
anemone replicas create "$PACK" --parts=engrams --drives="$DRIVE" --plan=1
anemone replicas create "$PACK" --parts=engrams --drives="$DRIVE"
anemone replicas verify "$PACK" --parts=engrams --drives="$DRIVE"
```

| What you need | What to copy |
| --- | --- |
| Another drive for n-gram reads, including with `--engram_ram_percent` below 100 | `--parts=engrams` copies the pack header, index and host n-gram rows. |
| Another drive for the rest of the model | `--parts=weights` copies everything except those rows. This includes the constants used to look up a row. |
| Both on the same drive | `--parts=all` is the default. Asking for the other part of an existing copy also completes it. |
| Another drive for a FITQ 2.0 overlay | Give the folder as MODEL. The original pack and overlay have separate digests and can go on different drives. |

A partial selection has the same length and offsets as the source pack. Holes stand in for the omitted
ranges. Use the disk column to budget space. For checkpoint 1214 the pack is about 517.3 GB and the
n-gram selection takes about 209.7 GB. Keep the original and the tokenizer. A copy can be removed or
become stale and is unsuitable as the only backup.

### List and verify

`list [MODEL]` and `verify [MODEL]` accept the source path or the digest printed by list. Omit MODEL to
inspect every model. Both accept several paths or digests. A pack digest has 16 lowercase hex digits.
A FITQ 2.0 digest has 64. Use the digest after the source moves or disappears. All four commands take `--parts=all|weights|engrams` and
`--drives=auto|MOUNT[,MOUNT...]`. The parts filter includes a whole copy that contains the requested part.

The table reports decimal GB. Drive rows show available space and eligibility. Source rows identify the
original. A copy row reports allocated space and what removing its name can free. A second hard link
makes that zero. `--json=1` writes one array with the same rows and exact `disk_bytes`, `freeable_bytes`
and `available_bytes`. The default is `--json=0`.

- **ready** means the receipt and file agree. Run `verify` to read the held extents and check their digests,
  or the manifest and copied shards for FITQ. A failed check exits 1 and leaves the copy in place.
- **partial** marks an unfinished operation or inconsistent metadata. Repeat the interrupted operation.
- **stale** means the recorded source is gone or its identity changed.
- **in use** means a lock or open file prevents exclusive access. Stop the reader or let the writer finish.
- **adopted** means another hard link exists. An **orphan** is a receipt left after unlinking a file.

### Create and resume

```sh
PACK=/srv/model.anemone
MAP=/srv/fitq2_map
DRIVE=/mnt/second
anemone replicas create "$PACK" "$MAP" --parts=weights --drives="$DRIVE" --plan=1
anemone replicas create "$PACK" --parts=weights --drives="$DRIVE" --copies=1 --plan=1
anemone replicas create "$PACK" --parts=weights --drives="$DRIVE" --copies=1
anemone replicas create "$MAP" --parts=weights --drives="$DRIVE" --plan=1
anemone replicas create "$MAP" --parts=weights --drives="$DRIVE"
anemone replicas verify "$MAP" --drives="$DRIVE"
```

Give `create` one or more packs and FITQ 2.0 folders in the order you want them copied. Options apply
to each model. The command rejects duplicate paths and aliases before making any copy. A plan deducts
the space for earlier selections on each drive. All models share the `--seconds` budget. A failed
model sets exit 1 and the command still tries later models while time remains.

Without a drive list, `create MODEL` considers distinct eligible drives, internal first and then by
available space. It skips the source drive and drives that already hold the requested parts. The default
is one copy on each remaining drive. `--copies=N` limits each model to 1 through 64 new or completed copies.
`--plan=1` prints the destination, additional space needed and projected free space. The default is 0.

The search checks `$HOME/anemone_engram_rnd/replicas` when HOME is on that filesystem, then
`MOUNT/anemone_engram_rnd/replicas` and `MOUNT/anemone/replicas`. Creation uses an existing copy
or the first usable directory. If no directory is writable, review the printed setup commands with the
drive owner. Linux must support direct reads, user extended attributes, unnamed temporary files and
file leases. Trimming a pack also needs hole punching.

- `--replica_floor_percent=20` keeps 20 percent of the filesystem free. Values range from 0 to 99.
  `--replica_external=1` opts into external devices for creation. The default is 0. Network and virtual filesystems
  and internal rotating drives remain excluded. Use the same override at startup for an external copy.
- `--copy_workers=24` sets 1 to 32 workers. `--rate_mib=0` leaves reads uncapped. A positive integer
  spaces reads at the requested MiB/s. The copy stage flushes and reads back the bytes before publication.
- `--seconds=1650` sets the copy time budget. Exit 75 means repeat the same command. Finishing outstanding
  writes, flushing and final verification can take additional time. A checkpoint stays outside the search
  until verification succeeds.

A FITQ 2.0 copy contains `fitq_manifest.json` and the present shards for the selected records. Shards
are indivisible. A shared shard stays while either part needs it. `--parts=engrams` requires the folder's
own packed n-gram rows for `--fitq2_tables=1`. For a map without them, select the original pack instead.
Official safetensors folders currently lack the stable extent digests required for a second copy.
Convert to a pack first. Keep using `anemone replicate` for EXL3 maps. Their receipted copies appear in
the inventory and can be deleted by digest.

### What startup reads

Start with the same source arguments as usual. The default `--turbo_load=1` finds receipted copies and
reports the role of each part copy. `--turbo_load=0` uses only the supplied locations. Automatic disk
lookups skip weights-only files. An explicit `--engram_sources` still selects its own files. With one
`--fitq2_dir` the search can add a verified second folder. With a pack under a FITQ overlay,
`--tp_load_copy_split=2` or `1` prefers the host and card locations that minimize the largest number
of bytes delivered by any one drive. Ties keep the usual first host and last card copies. Value 0
continues to choose by expected finish time.

In the FITQ load report each copy number describes a set of file locations. A read of a shard or
pack range absent from that set goes to the original location. The per-copy card and host totals
can therefore include bytes delivered by the original drive. The disk n-gram reader counts only
actual table sources.

Whole packs keep the original version 1 receipt. A part uses version 2 and a range map on the inode.
The v0.0.28-beta search skips it. In a private test that beta's `autotune --stage=copy` reported
`finalized_replica_unverified`, left the part in place and exited 0. Current `autotune --stage=copy`
and `replicate` skip part copies. Use `replicas create` to complete one. The existing `replicate --adopt`
and `--prune` options remain available.

### Times on NVMe

For checkpoint 1214 the pack and 2.60 bpw map shared an 8 TB NVMe drive. A fresh copy on a 4 TB
NVMe drive took **149.466 seconds for tables** (209.7 GB) or **249.199 seconds for weights**
(307.5 GB), including verification. The two measurements started from empty destinations, with
`--copy_workers=8` and `--replica_floor_percent=3`. The latter was a test setting. The default keeps
20 percent free. Running both commands on the same destination would complete a whole copy.

The table shows seconds to `/health` for one start per setting. The last two rows share their
baseline. A whole copy remained on a second, 2 TB NVMe drive throughout. Turning off discovery
left only the supplied files in use.

| Additional file on the 4 TB drive | TP4_FITQ2 off | TP4_FITQ2 on | PP5 off | PP5 on |
| --- | ---: | ---: | ---: | ---: |
| None | 48.093 | 37.900 | 49.304 | 33.101 |
| Tables only | 48.835 | 35.212 | 48.809 | 31.783 |
| Whole pack | 48.085 | 34.615 | 48.809 | 26.448 |
| Weights only | 48.085 | 36.426 | 48.809 | 28.114 |

With the tables-only file present and discovery on, TP4_FITQ2 took 40.443 seconds with all
tables on disk. The reader used all three drives.

Copying the 181.4 GB FITQ 2.0 map to the 4 TB drive took 304.547 seconds with eight workers
and a 3 percent floor. A separate verification took 186.727 seconds. With the whole pack copy on
the 2 TB drive and the map copy on the 4 TB drive, TP4_FITQ2 reached `/health` in 47.706 seconds
with discovery off and 32.338 seconds with discovery on. Each time is from one start after the
engine had checked the shards.

See [Validation](../VALIDATION.md#copies-of-a-model-2-january-2027) for the setup and byte comparisons.

### Remove a copy or reclaim one part

First review the plan. A nonempty plan exits **2** and prints the command to repeat with `--yes=1`.
Check the source, digest, mount and freeable space before confirming. The following examples are plans.

```sh
PACK=/srv/model.anemone
MAP=/srv/fitq2_map
DRIVE=/mnt/second
DIGEST=f81aecee94fad268
anemone replicas delete "$PACK" --drives="$DRIVE" --parts=engrams
anemone replicas delete "$PACK" --drives="$DRIVE"
anemone replicas delete "$MAP" --drives="$DRIVE"
anemone replicas delete "$DIGEST" --stale=1
anemone replicas delete --all_models=1 --parts=weights
anemone replicas delete --all_models=1
```

Choose exactly one MODEL or `--all_models=1`. Omitting `--drives` includes all eligible drives.
`--stale=1` limits removal to stale entries. The default is 0. Without `--yes=1` nothing changes.
An empty selection prints `nothing to delete` and exits 0. A confirmed run continues past refusals and
exits 1 if any operation failed.

Removing engrams unlinks a tables-only copy or frees just the row ranges of a whole pack. Removing
weights does the reverse. The smaller receipt is durable before the first hole. Repeat after interruption.
`--parts=all` also removes the command's abandoned partials and orphan receipts. Only owned, receipted
entries under the search directories are eligible. Open copies and held locks prevent removal. An adopted
copy can only be unlinked as a whole, leaving the other name and all its bytes. Review affected profiles
and run `anemone autotune /srv/model.anemone --retune` with the original profile and token arguments if needed.
That command can create missing replicas again.

## Tune storage

The owner recommends running `anemone autotune` once before serving, and again
after hardware changes. The engine discovers devices, copies missing replicas,
tunes the two actions and atomically saves a profile for later automatic reload.
Serving never invokes this command or starts a benchmark itself.

```sh
anemone autotune /srv/model.anemone --tokens=/srv/prompt1_ids.u32 --tokens=/srv/prompt2_ids.u32 --profile=/srv/runtime/storage-profile.json --seconds=1650
```

Loading the model and looking up n-gram rows are separate operations, so autotune runs in separate stages: replica
preparation (copy), the load stage and the Engram stage. Each stage has its own parameters, mechanism, state and
profile section. Without `--stage` the command runs the three in that order ([the run without
--stage](#the-run-without-stage)). `--stage=copy` runs the copy stage alone:

```sh
anemone autotune /srv/model.anemone --stage=copy --target=/srv/anemone_engram_rnd/replicas/model.anemone --profile=/srv/runtime/storage-profile.json
```

It prepares and verifies the replicas exactly as below, writes their verification and replica-search receipts, and
records its decisions beside the profile (`.copy.json`). It runs no tuning and writes no profile. The copy stage
refuses `--tokens` (the Engram stage's) and `--retune` by name.

`--copy_workers=N` (1 to 32, default 24) is the copy stage's own parameter: N worker threads, each taking one 64 MiB
chunk at a time through the source read, its SHA-256, the writes, the flush, the readback and the compare. The N
workers are one pool shared by all targets: with k targets a chunk costs 1 read + 1 hash + k writes + k readbacks. A
copy therefore runs at about N chunks over the sum of those stage times, until a drive's rate binds. The default of 24
measured fastest on the 9100 PRO host: 4.99 GB/s to one target against 3.62 with the earlier 4, and 4.55 against 2.77
to two (15 Nov 2026).\* The bytes and digests are the same at any count, and `--copy_workers=4` keeps the
earlier pace. The decisions record it (`"copy_workers"`), and each stage's `storage: copy stage` line reports its busy
seconds and its bytes per busy second.

\* outdated: measured with a development build for v0.0.3-alpha on 15 November 2026 (checkpoint 1017).

`--copy_hash_pairs=1` (the default) hashes the source two chunks at a time: a worker keeps a chunk whose readbacks
matched until it has a second of the same length, then computes both SHA-256 digests in one interleaved pass (the
x86-64 SHA extensions run two streams in about the time of one). The digests, and so the manifest, are the same; the
copy keeps one more 64 MiB buffer a worker. It measured faster on the 9100 PRO host: 96 GiB to one target at 24
workers copied at 4.93 and 5.02 GB/s paired against 4.84 and 5.00 with one hash a chunk (15 Nov 2026).\*
`--copy_hash_pairs=0` hashes one chunk at a time, the earlier default. The load stage refuses it by name.

\* outdated: measured with a development build for v0.0.3-alpha on 15 November 2026 (checkpoint 1017).

`--stage=load` runs the load stage alone. It tunes the TP host arena's read, the part of a TP load that fills the
host memory with the n-gram and front-end tables, through the loader itself (`tp_host_load_run`):

```sh
anemone autotune /srv/model.anemone --stage=load --profile=/srv/runtime/storage-profile.json
```

**Starting from folders.** The load stage needs a flat pack. A start from `--safetensors_dir` and
`--fitq2_dir` uses no pack's load section. For TP the host read uses `--tp_load_host_threads` (16 by default)
and `--load_piece_mib` (16 by default). `--reader_threads_per_copy` is a PP setting. On the 2.60 map the four
host extents took 16.26 and 16.26 s at the defaults. The fastest pair in a first sweep, 32 threads and 8 MiB,
took 17.28 and 16.50 s on the repeat. These are direct reads of the host tables alone.

- **Copies.** The copies are the ones serving would read: the source, then the receipted replicas that the replica
  search finds and that open beside it (`replicas_reader_open`). `--replica_external=0|1` is the search's policy.
- **Parameters.** Two parameters are tuned: the host arena's readers a copy (a cap on the host arena's own reads, 0 =
  no cap, the default) and the piece (`--load_piece_mib`, 16 MiB by default). The stage measures the host arena
  alone, so serving applies the section's readers to the host arena's reads only; the cards' reads beside it are not
  capped by them. `--tp_load_reads_per_copy` keeps its meaning, a cap on the whole TP load's reads, and when given
  it replaces the section's readers.
- **Points.** Every point is a real host load on serving's 16 host threads, with stealing between the copies and the
  chunk digests on the reading threads. It reads into an arena mapped afresh for the point in 2 MiB pages, as
  serving maps its own, so each point pays the first touch.
  - A point reads a window of the host-only extents, `--window_gib` (default 64) of whole extents. The window's
    start moves on by one window each point, so successive points read different regions.
  - The grid crosses readers 0, 1, 2, 3, 4, 6 and 8 with pieces of 4, 8, 16, 32 and 64 MiB: 35 arms, run twice.
  - **Order (17 Nov 2026).** Pass 1 runs the arms in a fixed balanced order: no two consecutive points share readers
    or piece, and every readers value and every piece value sits at the same mean position. Pass 2 runs them in the
    reverse order, so each arm's two points average the same position and a linear drift in time cancels in every arm's
    mean.
    The earlier order ran every piece in turn, small to large, so the piece was confounded with time.
  - Each arm ranks by the mean of its two points.
- **Warm-ups.** Before the first grid point and before the first confirmation point a process measures (a resume
  too), two unmeasured arenas of that point's size are mapped and touched page by page over its extents, so the point
  is not the first touch of an arena that size (15 Nov 2026: a cold first A D D A point read 8.9 GB/s against 35 to
  48; the first grid point without a warm-up, 4.41 GB/s at 360.8 s of CPU).\* Their bytes, wall and CPU times are
  recorded as `"grid_warmup"` and `"warmup"`, never ranked.

  \* outdated: measured with a development build for v0.0.3-alpha on 15 November 2026 (checkpoint 1017).
- **Cool wait.** Before each point the stage waits until every NVMe drive's composite temperature is below 60 °C, at
  most 180 s and never past the lease. The wait is recorded with the point, and a point that starts above the bound is
  flagged (`"hot_start":1` and `(started hot)` on its line).
- **Choice.** After the grid, the fastest arm other than serving's default (no cap, 16 MiB) runs A D D A D A A D
  against the default at twice the window: four points an arm, both at the same mean position.
  - The higher mean wins, even inside the noise: a faster option that reads the same bytes becomes the default.
  - Only means that are equal at the reported precision (GB/s to three decimals) go to the arm with fewer readers
    (no cap counts as the most), then to the smaller piece.
  - The spread (the larger arm's A D D A range over its mean) and the margin over the default are recorded beside the
    choice. When the default wins, the section holds the default's values. A spread over 25 % is flagged
    (`"spread_over_bound":1` and the selection line), not refused: look at the points before `--qualify`.
- **Temperatures and counters.** Every point records each NVMe drive's composite temperature before and after it, its
  user and system CPU time apart, and the kernel's counters of its arena's first touch over the point
  (`/proc/vmstat`: `thp_fault_alloc`, `thp_fault_fallback`, `compact_stall`, `compact_success`, `compact_fail`; a
  counter the kernel lacks is `null`).

Progress is kept in `<profile>.load-state` after every point. A lease (`--seconds`) or `--points_per_run=N` that
ends first exits 75, and the same command resumes. A stop signal (SIGTERM, SIGINT) or the lease's end during a warm-up
or a cool wait leaves that point unmeasured (`storage: load stopped before point N/78 was measured`): the run exits 75
and the same command measures it, so a lease is overrun by at most the point being read when it ends. A state written by the earlier stage (schema 3: the earlier order
and points) is named on one line and not resumed: the stage starts again. `--plan` prints the copies, the host bytes and the points without
reading. The stage refuses the copy stage's options (`--target`, `--copy_workers`, `--copy_hash_pairs`, `--manifest`,
`--verify`, `--replica_floor_percent`) and the Engram stage's (`--tokens`) by name.

**The load section.** The stage writes a schema 3 profile: `{"schema":3,"source":...,"load":{...}}`.
- **Other members stay.** A later stage's member, such as `"engram"`, stays byte for byte; writing the section again
  replaces only `"load"`.
- **Refusals.** A schema 2 profile (the retired combined tuning's) or another source's profile is refused by name
  before any point is measured (`--plan` prints `"valid":false` for it), and again when the section is written. While
  a schema 2 profile exists (at the default path too), give the stage its own `--profile` or move the schema 2 file
  aside.
- **Contents.**
  - The pack's header digest and size.
  - The copies' device keys, paths and filesystems.
  - `"tp"`: `readers_per_copy` and `piece_bytes`.
  - Every point, with its phase and pass, rate, CPU times, per-copy bytes, page counters, cool wait and temperatures.
  - The grid's and the confirmation's warm-ups: their bytes, wall and CPU times.
  - The selection: the winner, the challenger, the default, the eight confirmation rates in their order (A D D A D A A
    D), the spread with its bound and flag, the
    margin, whether it was an exact tie and whether the default holds.
  - `"pp"`: the PP loader's values are measured by real loads on the cards, not by this stage, so its defaults hold.
    Real PP5 serve loads (15 Nov 2026, A D D A) set its readers a copy to 4: 16.442 and 16.399 s against 16.854 and
    17.207 s with 2, the earlier default (`--reader_threads_per_copy=2`)\*; its piece stays 16 MiB.

    \* outdated: measured with a development build for v0.0.3-alpha on 15 November 2026 (checkpoint 1017).

The section is a candidate: `"enabled":0,"qualification":"candidate"`. `anemone autotune PACK --stage=load --qualify`
enables it once it names this pack and these copies.

A TP load applies an enabled section only while its pack digest and size, its copies' device keys in their order,
and the host threads and copy split it was measured with (16 and steal: `--tp_load_host_threads` and
`--tp_load_copy_split` at their defaults) match the load's. For an EXL3 map the read mode is part of the shape too: the
stage reads as `--map_reads` auto does (1 for a lone map, 3 with replicas), so an explicit `--map_reads` of another
value does not match (`load_section_stale_shape`), and auto or the same value does. Each parameter is taken from its knob when one is given, then from the section, then from
the default. The startup line `TP load read: R readers a copy (knob|profile|default), piece P bytes (...)` says which
applied (`profile = default` when the section's value is the default's), and when the section was not applied, why: `missing`, `not_a_stage_profile`, `no_load_section`,
`load_section_malformed`, `load_section_candidate`, `load_section_stale_pack`, `load_section_stale_copies` or
`load_section_stale_shape`.
Without a profile the TP load reads exactly as before. With a FITQ 2.0 map over a flat pack, both stages
use the identity of the pack that supplies the original tables. A map that supplies its own tables
cannot use the original pack's measurements for them.

Run `anemone storage-report PROFILE` to check the saved sections against the pack and copies a new run
would find. It names each current section as a candidate or qualified and gives the reason for a stale
one. A candidate still needs `--qualify`. The start checks each section against the copies it actually
uses. For example, `--turbo_load=0` can leave a start with fewer copies than the report found.

`--stage=engram` runs the Engram stage alone. It tunes serving's step I/O, the path that reads the n-gram tables'
blocks from the drives when the Engram fit puts tables on disk (`--engram_step_io`, the default for disk Engram on
PP5, TP4_PRO, TP4_EXL3, PP4_FITQ2, PP5_FITQ2 and TP4_FITQ2), through serving's own code (`engram_steps` over the drives' I/O rings):

```sh
anemone autotune /srv/model.anemone --stage=engram --tokens=/srv/prompt1_ids.u32 --tokens=/srv/prompt2_ids.u32 --profile=/srv/runtime/storage-profile.json
```

- **Copies.** The copies are the ones serving's disk store reads: the source, then the receipted replicas that the
  replica search finds and that open beside it, each admitted as serving admits it (its medium, and no second path to
  one physical drive). An EXL3 map is refused by name: the disk store reads packs.
- **The store.** It opens as serving opens it with no RAM share and no cache, so every block is read from a drive:
  the worst case, whose per-read path a store with a RAM share runs for fewer reads. The digest scan it runs at open
  is timed and recorded (`"scan"`).
- **Methods.** The stage tries io_uring and Linux native AIO. It measures each that opens, 32 settings apiece.
  With step I/O on, `--engram_io_method=1` requires io_uring and 2 requires AIO. Automatic (0) tries io_uring
  first, then AIO if setup fails, for instance under a system call filter. If neither opens, serving keeps
  per-row gathers unless `--engram_step_io=1` was given. `--engram_step_io=0` always reads row by row.
- **Settings.** Each method runs with 1 to 4 I/O threads a copy (`--engram_io_threads`), a busy-poll window
  of 0, 50, 200 or 1000 µs (`--engram_spin_us`) and pinning off or on (`--engram_io_pin`). Serving defaults to
  four threads on TP4_FITQ2 with `--prefill_row_owners=1` and two elsewhere, 200 µs and pinned. The comparison
  arm is the first available method with two threads, 200 µs and pinning. The fit decides the RAM share.
- **The trace.** `anemone autotune PACK --stage=engram` alone uses a repeatable sample of 8,192 ids made
  from letter groups in the command's help. The sample is synthetic. For your prompts give `--tokens=FILE`
  (at most 16 files, 1 MiB together), one case of little-endian uint32 token ids per file. Make them with
  `tools/models/deepseek_v41_flash/measure/engram_trace tokenize TOKENIZER_TABLES MESSAGES_JSON OUTPUT_U32` (`make -f
  tools/models/deepseek_v41_flash/measure/engram_trace.mk`), for example the prompts of the golden dataset
  ([anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden)), one
  messages file a prompt. The rows come from the pack's hashing constants, as serving computes them. The profile
  records the files' digest, cases, tokens, rows and distinct blocks, never a token.
- **Points.** Each point opens a flight in the shape of one serving pipeline (9 steps of 1024 slots, serving's read
  limit). It replays the trace at eight levels. D1, D2, D4 and D8 run 1, 2, 4 and 8 streams of 8-token
  decode steps. P1 and P2 run 1 and 2 streams of 1,024-token chunks. M records four decode streams beside
  a prefill stream. F reads an 8,192-row prompt front. Each of four cards takes two stripes of 1,024 rows
  and a separate record per table. All eight records issue before the first wait, with up to 128 reads
  outstanding apiece. A short last chunk repeats its own rows to fill the front.
  Each stream walks the trace once from its own first case, for up to 4 s. The stage records p50, p99 and
  p99.9 times to the first table (needed at layer 1) and to all tables. It also records rows a second, CPU time
  over wall time, reads per copy, flight counts and drive temperatures before and after the point.
  - Point k shifts the trace by k × 7,919 whole blocks to vary which blocks the drive reads while keeping
    the repeats within the prompt.
  - After its levels every point reads the first steps of each level and a prefill chunk again through the per-row
    path and compares the rows byte for byte. F checks both ends of each stripe. A difference stops the run
    and names the point, level, table and step.
- **Order.** An unmeasured warm-up of the default arm runs before the first point a process measures and again
  before its first A D D A point. The trace seeds the order of the grid. A point with a retired ring,
  a failed read, a copy left failed or a drive over 75 °C is disturbed and measured again after the grid; an arm
  disturbed twice is left out, and the run is refused when it is the default's. A drive over 75 °C before a point
  ends the run with exit 75.
- **Choice.** The fastest arm other than the default (the challenger) runs A D D A against the default, a slot at a
  time: a disturbed A D D A point is measured again in its slot, the order kept, and when a slot is disturbed twice
  the A D D A ends and the default holds, named in the section (`"adda_disturbed_twice":1`) and on the selection
  line.
  - An arm's cost is the geometric mean over the eight levels of the first table's p50, each level the mean of the
    arm's two A D D A points, so each level counts by its relative change (they range from microseconds to tens of
    milliseconds).
  - The lower cost wins, even inside the noise, unless a level of the challenger is slower than the default's by
    more than that level's own spread (the larger arm's range over its mean): balanced holds no measured loss, so that
    level blocks it, and the section names it (`"blocked_by"`).
  - Costs equal at the reported precision (0.1 µs) go to the arm with fewer cores, then to the default.
  - The margin and spread are recorded beside the choice; a spread over 10 % is flagged, not refused.

Progress is kept in `<profile>.engram-state` after every point. A lease (`--seconds`, 1 to 1650, default 1650) or
`--points_per_run=N` that ends first exits 75, and the same command resumes; the progress is resumed only for the
same pack, ordered copies, trace, available methods and flight shape. The stage removes it after writing the
section. Older or mismatched state prints `stale or invalid Engram state` and starts a fresh grid.
`--plan` probes setup without reading the tables. Its `methods` field is 1 for io_uring, 2 for AIO or 3 for both.
It also reports copies, trace counts, levels, grid size and points done. The stage refuses unreadable token files,
a host where neither method opens, options of other stages and the retired `--prompt`. Measure on idle drives.

**The engram section.** The stage writes the `"engram"` member of the schema 3 profile with its own schema 2.
The `"load"` member and every other byte stay. A schema 2 profile or another source's is refused by name before any
point, as for the load stage.
- The pack's header digest and size; the copies' device keys, paths and filesystems.
- `"shape"`: the interface (`"flight_step"`), the steps and slots, the read limit, the RAM share (0) and cache (0) it
  was measured with, the decode, prefill and front sizes, cards, front slots and levels.
- `"trace"`: its identity, cases, tokens, rows and distinct blocks.
- `"step_io"` holds `method` (1 or 2), `threads_per_copy`, `spin_us` and `pin`.
- `"scan"`: the startup digest scan's readers a copy, bytes and time.
- Every point (warm-ups, grid, re-measures, A D D A) with each level's numbers, cores, per-copy reads, retirements,
  fallbacks, its disturbance and temperatures.
- The selection: the winner, the challenger, the default, the points that held the A D D A's slots and their costs,
  each level's spread and loss, the costs, margin, spread with its bound and flag, whether it was an exact tie,
  whether the default holds, whether an A D D A slot was disturbed twice, the level that blocked the challenger and
  the arms left out.

The section is a candidate: `"enabled":0,"qualification":"candidate"`. `anemone autotune PACK --stage=engram
--qualify` enables it once it names this pack, these copies and the flight shape of one of serving's step pipelines
(9 steps of 1,024 slots). Check the choice on your own workload before enabling it. An enabled profile can
override the four-thread default. If its method no longer opens, serving tries the other and prints why.

Serving applies an enabled section where step I/O starts, only while tables are read from disk (`--engram_ram_percent`
below 100, by the knob or the fit) and only while it names this pack, exactly the disk store's copies by their device
keys in their order (`--engram_sources` naming other copies makes it stale) and that flight shape. Each
parameter is taken from its knob when one is given, then from the section, then from the default; the RAM share is
never the section's. The startup line `engram step io: N copies, T threads a copy (knob|profile|profile =
default|default), spin S us (...), pin P (...), ...` says which applied, and then `engram section applied` or `engram
section not applied: REASON`, one of `profile_off`, `missing`, `not_a_stage_profile`, `no_engram_section`,
`engram_section_stale_schema` (including earlier sections), `engram_section_malformed`,
`engram_section_candidate`, `engram_section_stale_pack`, `engram_section_stale_copies` or
`engram_section_stale_shape`. With every table in RAM no step I/O starts and the section is not read.

The load and Engram stages share only the schema 3 profile's container (a member's splice, the writable check and the
qualify flip, by the member's name), the pack and copy identity reader and matcher (the pack's header digest and
size, the copies' device keys in order: they name the pack and the replicas, and are no tuning parameter,
measurement or decision), the drives' temperature reader and the clock helpers; each stage's parameters, mechanism,
measurement, state, the schema of its own fields and its selection are its own.

## N-gram tables on NVMe

Use a flat pack for tables on disk. Set `--engram_ram_percent=0` for all on disk, 100 for all
in memory, or a percentage between them. To read several drives, give the pack paths in
`--engram_sources` separated by commas. A start from the two folders alone needs all the tables in RAM.

First token of a cold prompt in ms (tok/s), median of three visits, v0.0.28-beta on 2 January 2027.
Four CMP 170HX cards, TP4_FITQ2 with the 2.60 map, `--prefill_row_owners=1` and prefix reuse off.
Writing is one user alone. The third drive holds just the header, index and host tables.
The Linux AIO rows used a filter that refused io_uring.

| Tables in RAM | NVMe drives | Method | 8,000 | 60,000 | 120,000 | Writing, tok/s |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 100% | 0 | — | 1,744 (4,588) | 6,696 (8,961) | 12,845 (9,342) | 183.89 |
| 50% | 1 | io_uring | 1,928 (4,148) | 6,812 (8,807) | 12,982 (9,244) | 179.62 |
| 14% | 1 | io_uring | 2,002 (3,997) | 6,955 (8,627) | 13,091 (9,166) | 177.48 |
| 0% | 1 | io_uring | 2,043 (3,915) | 6,942 (8,643) | 13,139 (9,133) | 177.19 |
| 14% | 2 | io_uring | 1,916 (4,175) | 6,783 (8,845) | 12,927 (9,283) | 176.50 |
| 0% | 2 | io_uring | 1,922 (4,163) | 6,821 (8,796) | 12,947 (9,268) | 176.63 |
| 0% | 3 | io_uring | 1,893 (4,226) | 6,790 (8,837) | 12,904 (9,300) | 176.80 |
| 14% | 1 | Linux AIO | 2,048 (3,907) | 6,938 (8,648) | 13,130 (9,140) | 177.30 |
| 0% | 1 | Linux AIO | 2,060 (3,884) | 6,951 (8,632) | 13,142 (9,131) | 177.16 |

[All placements and checks](../VALIDATION.md#v0028-beta).

<a id="the-run-without-stage"></a>
**The run without --stage.** `anemone autotune PACK` without `--stage` runs the copy, then the load stage, then the
Engram stage, each through its own command line with `--profile`, `--replica_external` and what remains of
`--seconds` (the Engram stage's at most 1650). It takes the copy stage's options, `--tokens` for the Engram stage and
`--retune`.

- A stage whose section names this pack and these copies (a candidate or qualified one) is skipped with one line,
  `storage: autotune stage=load skipped: its section names this pack and these copies (--retune measures it
  again)`; `--retune` runs it again, and it writes its section again as a candidate. A section that names another
  pack or other copies is not current: its stage runs, the line naming the reason (`load_section_stale_copies`).
- Without `--tokens` the Engram stage is skipped with one line (`storage: autotune stage=engram skipped: no
  --tokens ...`).
- A stage that runs says why first: `storage: autotune stage=engram runs (no_engram_section)`, or `(--retune)`.
- The first stage that does not finish ends the run with its exit: 75 when the lease ends or a stop signal arrives,
  and the same command resumes (a finished stage is then skipped as current). A `--retune` run is a series until a
  run of it ends with an exit other than 75: `<profile>.retune-series` names each stage that finished in it, so the
  same `--retune` command repeated after exit 75 skips a finished stage whose section is still current
  (`storage: autotune stage=load skipped: it finished in this --retune series ...`) and resumes the rest. The last
  line is `storage: autotune stage=all exit=N resumable=0|1`.
- `--plan` prints the copy's plan, then one line a later stage: whether it would run, and why, or be skipped.
- Before any copy, a profile the later stages would refuse (a schema 2 file, another source's) is refused by name.

**The combined tuning (retired in v0.0.4).** The earlier `anemone autotune PACK --tokens=FILE --prompt=N` measured
the copies' lookups through the per-row path with per-copy weights and wrote a schema 2 profile with both actions in
one file. It is retired: the load and Engram stages replace it. Its lookup points measured a path serving no longer
uses from disk tables (step I/O), its `step_io` block was never read by startup, and its `turbo_engram` RAM share
overrode the RAM fit. `--prompt` is refused by name, by every stage: the Engram stage replays every `--tokens` case
whole.

**Migration.** There is no automatic conversion.
- The combined tuning wrote its profiles inactive (`"enabled":0`), so none is active without a hand edit.
- Serving still reads an existing schema 2 profile exactly as before (its reader goes in a later release).
- The stages refuse to write into a schema 2 file by name: give them another `--profile`, or move the schema 2 file
  aside.

`--plan` performs read-only device/argument planning without copying, tuning,
creating directories or writing a profile. For each selected target it also
prints what a run would do with the partial beside it (`storage: plan checkpoint
<partial> none|engine|adoptable|foreign|held|unknown bytes=N allocated=N: <action>`)
and counts the kinds in its JSON line. It checks in the run's order: the directory,
the profile's folder (it must be this user's alone: owned by this user and writable
by no group or other user; a missing one the run creates 0700), the copy lock (and
whether the run may create or write it: a read-only filesystem
or an unwritable directory is refused there, and nothing is removed), a final beside
the partial, the earlier copier's lock, the journal, the space admission (also for a
directory the run would create) and the adoption proof, so a refusal that comes
before the proof is named as such, never as adoptable. It holds no lock (each one is probed
shared and released at once), creates nothing and writes no journal; an adoption
proof reads the leading chunks with O_NOATIME. A directory it cannot open is
`unknown`, with the error.

Use repeated `--target=/mount/anemone_engram_rnd/name/model.anemone` to choose
explicit full-copy destinations, or omit targets for device discovery. Existing
verified finals are reused; an existing partial is read and hashed chunk by
chunk, including chunks whose progress bits are set. Corrupt partial chunks are
repaired; corrupt finalized files are excluded without overwrite. The engine
can reuse a complete existing schema1 source manifest with `--manifest=FILE`;
otherwise it builds the manifest during the same source fan-out pass.

Copy preparation is engine C, with full preallocation before any payload write,
statx-verified direct-I/O alignment, 24 chunk workers by default (`--copy_workers`), 64 MiB hash chunks
and 8 MiB io_uring pieces. Each source chunk is read once and shared by every target
that needs it; simultaneous writes have bounded backpressure from slow devices.
In-process SHA-256 (SHA-NI on x86-64, plain C rounds elsewhere), target fdatasync and
readback, durable chunk bitmaps and non-overwriting rename protect publication.
A written chunk is read back only once 8 GiB more were written to its target after
it and an fdatasync covering it returned, so the read comes from the flash, not the
drive's DRAM cache (8 GB on the 9100 PRO 8 TB, 4 GB on the 9100 PRO 4 TB and 990
PRO). The readback is compared byte for byte with the chunk's source buffer, which
is hashed against the manifest only after that comparison: one hash a chunk, and a
buffer that changed in memory at any point fails one of the two. A chunk enters
the journal only once a readback after its lag verified it (a read inside the lag
proves no flash, so it verifies the chunk for this run's publication but claims
nothing); the journal is saved once a GiB of claimed chunks
and at the run's end, not once a chunk. The retained source buffers cost the lag
plus one 64 MiB chunk a worker and one more, about 8.3 GiB for the whole run
whatever the number of targets; the copy is refused as `insufficient_memory` unless
MemAvailable exceeds that by 8 GiB. A run that would create a target (neither its
final nor its partial exists) checks this before it creates anything, so a refused
first run leaves no partial; a resumed run checks it once its targets are open. A
run that writes no target (every included one is a final it only verifies) retains
nothing: one buffer a worker and one more, and no memory refusal. A failed target
holds no chunk's lag. The run's last 8 GiB (and, on a resume that writes a target
only in places, a chunk read back when every buffer waits and none has passed its
lag) are read back inside the lag, after the flush. At a stop (the run's deadline
or a stop request) no chunk is written any more, and the written chunks still
waiting are read back at once, inside the lag and counted, for at most 10 s, so that
a bad write is found by this run; they stay unclaimed. A worker whose readback
outlasts that limit ends the lease as timed out and resumable, not as an I/O
failure. The next run reads every chunk of the
partial again before it publishes, claimed or not, and publication rests on those
reads. A chunk the journal claimed was read back once already after its lag, so
its read verifies it again. A chunk the journal had not claimed (one the stop read
back inside the lag or never read back, or one written before a crash) may have
been written in the stopping run's last 8 GiB, so its read may come from the
drive's cache: it is counted inside the lag. A chunk with no manifest hash yet (a first copy's, whose
hash comes after its readback) is written again rather than read. The copy's report
line `readbacks=N inside_lag=M` counts all of these. io_uring refusal uses threaded
direct preadv/pwritev, with a visible mechanism line. Target containers owned by
the runtime are secured to0700; no mount or filesystem configuration changes.
FIEMAP after publication records count/largest extent and warns on fragmentation.
Per-device written/verified bytes, elapsed time, GB/s and resumability are visible.
Shared/reflink/encoded or unknown allocations receive no space credit on resume.
No borrowed-source cache advice or global cache drop is used.

The command checkpoints across bounded leases: exit75 means repeat the SAME
command with the SAME profile/manifest/targets. Only fully verified files enter
tuning. A partial stays only with explicit durable resume state; space/policy
refusals remove its owned partial. Each invocation rechecks identities and floor.
Progress is stored beside the profile (`.copy.json`, `.load-state`, `.engram-state`, and the source
manifest) and beside each replica (`.copy-state`, `.copy-lock`). Do not remove
these during an active or resumable run. Copy time is separate from tuning and
ordinary startup/lookup measurements. All copies/benchmarks need the operator's
CPU/disk window with GPU idle and no model load or timed GPU job.


Sequential startup loading and random Engram lookup are separate actions. They
share device discovery, physical identities and verified copies, and have
independent measured weights and settings. Without an enabled qualified profile,
ordinary startup scheduling and all-RAM Engram remain the defaults. No axis
selects an unqualified storage profile.

Default candidates are internal local nonrotational NVMe/SSDs. Discovery resolves
partitions and dm/md slaves to physical disks/controllers; overlapping sets and
several mounts of one disk cannot create extra bandwidth. Network filesystems
and transports, FUSE, tmpfs/ramfs/overlay, loop/virtual devices and unknown
physical topology are excluded. The checks use filesystem/mount information,
sysfs topology/flags and udev ID_BUS when available. SD/MMC, removable media and
USB enclosures require `--replica_external=1`. This explicit override permits
external media, including a forced slow external disk, but never network/virtual
storage. Internal rotating disks stay excluded. Inclusion still requires stable
identity, space, verification and explicit performance qualification; slow media
can receive a small or zero measured share.

Before each copy, available filesystem bytes must cover the remaining allocation
plus `--replica_floor_percent` of total filesystem bytes (default20, range0..99).
Already allocated resumable chunks are credited, and an existing finalized file
needs no new allocation. The tool checks the floor during copying and checks
media/identity/space again immediately before atomic publication. A device that
does not fit is automatically excluded, with one product reason line; processing
continues for the remaining candidates. Only the process holding the target's
`.copy-lock` removes a partial, only its own (a `.copy-state` journal whose pack,
hardware key, geometry and inode match, or a partial it created; never an
adopted one), and only for a space, read-only or explicit media-policy refusal, including a
mid-copy shortfall. Every other refusal (a describe, identity or I/O failure, any
transient) keeps the partial and its journal and prints one line naming the file,
its size and the reason. An engine checkpoint beside a final is removed once the
final verifies every byte, and its bytes count as available meanwhile.

A partial with no matching journal is foreign, such as one an earlier copier left.
The engine never removes or changes it. It adopts one only on proof: an owned
regular file of the pack's size, not written for 15 minutes, whose leading chunks
(the first at least, up to 1 GiB) hash to the source manifest and which does not
change while they are read. Adoption writes the journal (schema 2 records the
adoption); every chunk is then verified again as the copy resumes, and an adopted
checkpoint is never removed: it only completes into the final. For every target not
yet final the engine also takes the earlier copier's lock (`.<name>.copy.lock`, as
`tools/storage/manager.py` takes it) right after its own and holds it to the end of
the run, so the two never work on one partial: while that copier holds it the
target is refused as `copy_in_progress`, and nothing is adopted, resumed or
created. A lock is tried three times 1 ms apart before another holder is assumed. Any other
foreign partial refuses its target as `foreign_partial_kept`, with a line saying it
is kept and what to do: move or remove it once no copier holds it. A target whose
`<name>.copy-lock` another copy holds is refused as `copy_in_progress`, and its
partial is left unexamined; a refusal that comes before the proof (space, for
example) says the partial was not examined for adoption, with no removal advice. A
fresh partial is created unnamed and linked at its name only once its journal is
saved, so a killed run leaves no partial without a journal; it counts as the run's
own only once linked, so a failed link never removes a file another writer put at
that name, and a failed directory sync after the link keeps the journaled
checkpoint (`copy_device_io_failure`).

After a final's full verification (its copy, or a later full read) the engine writes a verification receipt beside
it, `<name>.verified`: the device's hardware key, and the inode, size, mtime and ctime the verification started
from, a digest of the manifest's chunk hashes and the pack identity, written atomically. A later run whose final
still matches its receipt reads only a few random chunks of it (a spot check) instead of every byte, so a resumed
autotune spends its lease on tuning; any change of hardware key, inode, size, mtime, ctime, manifest or pack forces
a full read, and `--verify=full` always reads every byte. The receipt and the copy journal name the device by its
hardware key, not its device number, so a reboot that renumbers NVMe partitions keeps both. A final that changes
while a run verifies or spot-checks it is refused for that run and gets no receipt. A final that fails its
verification loses its receipt at once (unlinked, its directory synced), so a crash later in the run cannot leave
it; a final refused for any other reason (identity, space, policy) keeps it. The decision records give a final's
`receipt_trusted_bytes` beside its `verified_bytes`. The trade-off: bytes that change with no metadata change (a
device's silent corruption) are caught only when a spot chunk lands on them or by `--verify=full`.

Serving never trusts a replica's bytes on its receipt: every read is checked against the pack's own digests and
falls back to another copy, so a receipt only spares autotune's verification pass.
- Turbo load (PP): each extent that arrives, on a card or in host memory, is digested and compared with the pack's
  extent digest (source/engine/storage/load/loader.c:443); an extent that differs is read again alone from each live copy in turn until
  its digest is the pack's, else the load fails with "has the digest of the pack on no copy" (source/engine/storage/load/loader.c:461,
  496).
- Turbo load (TP): each extent is digested before it is staged (source/engine/storage/load/tp_load.c:374); a wrong digest faults that
  copy and the next is read (source/engine/storage/load/tp_load.c:379), and no matching copy fails the load (source/engine/storage/load/tp_load.c:381).
- Engram on disk: at open each table is read from one copy and accepted only if its digest is the pack's table digest,
  else the next copy is read (source/engine/engram/engram_disk.c:173); the per-block digests come from that verified read. Every
  later block read is compared with its block digest and falls back to the next copy, healthy copies first
  (source/engine/engram/engram_disk.c:354); the batched io_uring path checks each block the same way and repairs a mismatch through
  that read (source/engine/engram/engram_disk.c:475), and the bounded cache holds only blocks that passed (source/engine/engram/engram_disk.c:493,
  559). The RAM prefix is copied from the verified open read. Each copy also
prints where its time went: one `storage: copy stage <name>` line per stage (source read and hash, target read and
hash, write, flush, readback read and hash, journal) with its busy seconds summed over the workers and its bytes per
busy second; `tests/replica_copy_bench_test` runs the copy on real folders for these numbers. Interruptions may
retain a resumable partial;
partial files never enter a serving profile. No floor is lowered automatically.
New learned copies belong only in new `anemone_engram_rnd/` directories.

Source manifests use schema1 and64MiB SHA256 chunks. Resuming hashes durable
partial chunks before reuse, verifies source bytes, writes/fsyncs and reads back.
Publication uses Linux non-overwriting rename, directory fsync and an atomic
complete receipt. A corrupt finalized replica is excluded without repair or
overwrite. Cache advice applies only to this task's destination files, never
borrowed source packs; no system cache is dropped. Copy/tune commands require
an explicit queue-owned window and quiet-marker directory. They never acquire
the GPU lock; schedule copies with idle I/O priority outside model loading and
timed work (some device schedulers do not implement that priority).

Every normal load/generate/serve start checks an owned profile before model
loading. Default location: `$XDG_CONFIG_HOME/anemone/storage-profile.json`, or
`$HOME/.config/anemone/storage-profile.json`. An installation can choose a fixed
adjacent location with `--storage_profile=/absolute/path/storage-profile.json`
or `ANEMONE_STORAGE_PROFILE`; the CLI wins and `off` disables reload. With
loading enabled and no valid profile, startup prints the `anemone autotune`
hint; an explicit `off` is a choice and prints no hint. Explicit
replica-policy flags bypass the saved profile. Explicit settings in another
action's family override that action. No start benchmarks, copies or retunes.

The retired combined tuning wrote schema 2 profiles, and serving still reads them; no command writes one any more
(the stages write schema 3, above). Source manifests remain schema1. Schema 2's required shape:

```json
{
  "schema": 2, "enabled": 0, "created_unix": 0,
  "source": "/srv/model/source.anemone",
  "manifest": "/srv/model/source-manifest.json",
  "manifest_sha256": "<64 lowercase hexadecimal characters>",
  "replica_policy": {"external": 0, "floor_percent": 20},
  "decisions": [
    {"path": "/srv/anemone_engram_rnd/replicas/model.anemone",
     "key": "<hardware SHA256>", "included": 1, "reason": "eligible",
     "mount": "/srv", "model": "example SSD", "transport": "nvme",
     "filesystem": "ext4", "physical_devices": ["0000000000000001"]}
  ],
  "devices": [
    {"path": "/srv/anemone_engram_rnd/replicas/model.anemone",
     "key": "<hardware SHA256>", "load_weight": 3, "engram_weight": 7}
  ],
  "turbo_load": {"enabled": 0, "threads": 1, "mechanism": "direct_pread", "share": "steal"},
  "turbo_engram": {"enabled": 0, "ram_percent": 50, "cache_mib": 256,
                   "io": 1, "mechanism": "uring_fixed_direct",
                   "step_io": {"selected": "hybrid", "threads_per_copy": 2, "spin_us": 200, "pin": 1,
                               "applies": "serving PP5 or TP4_PRO from disk tables", "evidence": "..."}}
}
```

Schema 2's `turbo_engram.step_io` block recorded serving evidence, not a measurement of the tuner's, and startup
never read it. The step I/O selection serving applies is the schema 3 profile's `"engram"` section, written by the
Engram stage.

This inactive example is not a tuned configuration. Weights are relative request
shares from separately measured aggregate winners, never assumed equal or derived
only from solo rates. Zero can remove a device from one action; no positive
surviving weight disables that profile action. For startup loading, a profile
supplies the copies and the readers per copy, and by default the readers of every
copy steal the next piece, so a faster drive reads more: the load weights choose a
piece's copy only with `--load_tuned_weights=1`, a static split kept for
comparison (with equal weights the slowest drive paces the whole load). Every active device must match
an included decision; excluded candidates remain in `decisions` with their reason.
Reasons are fixed named codes, not arbitrary text. Missing fields or schema1
profiles safely fall back and need explicit operator migration/qualification.

The hardware key covers physical topology, model/serial/WWN/firmware, relevant
PCIe/USB/card identity, filesystem UUID, mount/type/options and kernel. Reload
checks policy, current identity, free floor and every replica SHA256 chunk.
Removed, changed, short, corrupt or duplicate devices drop individually with
visible reasons; the remaining verified devices retain their relative shares.
A duplicate physical device (two paths to one disk, or one replica recorded
twice with identical decisions) keeps the first verified path and excludes the
other with a line naming both paths and the shared physical identity.
An EXL3 map (`.exl3map`) lies on the drive of its largest source file, not on
the drive of the map file. That drive is the one used for the duplicate test,
for its key and in the storage lines, and so is the drive a replica search sets
the source on. An EXL3 profile's source is its map. Its identity and every
manifest chunk are those of the logical pack, read through the map reader.
The map is never a disk lookup source, because the disk store reads packs. A
profile whose only verified device is the map loads from it and keeps lookup
off: `storage profile: fallback engram_sources_none`. Only a
structurally invalid profile is refused: bad schema or fields, a digest
mismatch, a contradictory decision for one path, or a foreign source pack
identity.
Previously excluded candidates are reconsidered for diagnostics but never
silently added or benchmarked. No verified device gives safe defaults. A missing
original source can use a verified byte-identical replica; a changed existing
source cannot silently select an older model. Files remain immutable while used.
Full verification is ordinary startup cost and must fit the serving readiness
budget; one-time manifest/copy/tuning is excluded from startup comparisons.

Decisions use product stderr lines in every build, including release:

```text
storage: replica /mnt/test (fixture_ssd, usb, 0000000000000001) excluded: external_device_requires_override (use --replica_external=1)
storage: replica /mnt/test (fixture_ssd, nvme, 0000000000000001) included: verified_identity_and_bytes load_weight=3 lookup_weight=7
storage: replica /srv/b/model.anemone excluded: duplicate_physical_device (shares physical device 0000000000000001 with kept replica /srv/a/model.anemone)
```

The space reason also prints required bytes, floor percent and available bytes;
network refusal names the filesystem. Reload also prints fixed old/new reason codes when a decision changes.
An excluded network decision keeps its recorded reason at reload and its path is
never described again, and a path below an automount that has not fired is
refused before any filesystem call, so startup never touches a network mount. An
explicit `--target` below such an automount is refused as `automount_not_mounted`,
and nothing is created there.
A destination or mount point that is no UTF-8 is refused
(`destination_directory_policy`) and recorded with U+FFFD in its place; the rest
of the profile stays readable, and two such refused decisions that read alike do
not contradict each other. A source, `--profile` or `--manifest` path that is no
UTF-8 refuses autotune before any copy.
No prompt, request, credential or serial
is printed. Model-free `anemone storage-device PATH`, `storage-room PATH BYTES`,
`storage-scan [--replica_external=1]` and `storage-report PROFILE` for the older schema 2 expose the same
live policy and saved-profile revalidation without opening a model/CUDA context.
Report revalidation reads full replica hashes; schedule that I/O appropriately.
`storage-report PROFILE --metrics=1` emits the bounded info family documented in
[METRICS.md](../METRICS.md). The optional metrics server consumes an immutable
startup snapshot, with no disk scan or allocation on scrape.

The initial runtime subset is direct pread startup with thread count/shares,
and direct/fixed-file io_uring lookup with RAM share and bounded cache. Broader
per-device mechanism/flag/queue/stripe/affinity search and native optimization
remain explicit qualification work. Each plan point explicitly names its device keys. Changed or excluded devices remove only points
that depend on them; remaining devices can still be measured. Available-byte fluctuations do not
change a stable identity. The pinned-plan runner stores measured and
refused points, solo/aggregate/contention conditions, native gates and runners-up.
Unsupported or native-unqualified winners cannot be published. `publish` checks
both winners, exact configs/weights, every decision/identity and the manifest,
then validates with the engine and writes temp+fsync+rename+directory fsync.
An identical repeat is idempotent; replacement requires explicit `--retune`.

The runtime owner installs a qualified profile, launch change and guarded restart.
There is no in-place model-pointer replacement. Each later start, including after
reboot, reloads the saved profile; no implicit tune runs during boot. Numerical,
state and paired startup/TTFT/decode/prefill/concurrency gates remain required
before four-axis promotion.
