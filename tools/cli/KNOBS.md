<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Anemone knob catalog — Track S, 5 November 2026 (parser3d883e5 / main39980c7)

Parser/source base: the R&D tree's merge `3d883e5` of verified main `39980c7`; generated catalog and measured-table changes have separate commits. Numeric defaults come from the fresh Linux probe plus the documented placement-dependent resolution. The six P/Q cache controls are primary; defaults remain0/0/30/1024/256/120. Earlier O/HC/N/M integrations remain. S09/f139 frozen inputs retain their own epoch; source availability, numerical qualification and axis admission remain separate. Values/defaults for the numeric table were evaluated by a Linux
the recorded native host probe, rather than inferred usage prose.
The table has one row per option and command context, including auxiliary subcommands and separately
labelled track-only options. `anemone help knobs [prefix]` is generated from this file. The packet and
the R&D tree's KNOBS.md of 5 Nov 2026 are identical. Regenerate help with `python3 tools/cli/generate_help.py`.

`same bits` means a candidate preserves the stated recipe's arithmetic, not that every value has passed both
references. A numerical selector is classified by its changed path, not its default. `precision up`, `sum order`,
`lossy`, and `draft-only` follow the R&D pipeline notes of 5 Nov 2026. EXL3 checkpoint fidelity and original DeepSeek
bitwise equivalence are different gates. Original exact is limited to the admitted serial M1 text/C1 recipe;
that scope does not qualify other original or EXL3 tuples.
Draft-policy, calibration, proposal and cost controls are draft-only only when the selected target
verification widths/forms preserve target bits. They have conditional sum-order consequences otherwise;
matching token IDs or text alone does not prove selected-logit preservation. See gate D and the controlled
S06 policy0/policy1 result below. A historical draft-only label carries this qualification.
For sampler/output/template controls, "sum order" conservatively marks changed output rather than an arithmetic
identity claim; they do not imply approximate storage. Non-numerical resource/I/O controls are same bits subject
to the usual workload/schedule boundary. Mixed/prefix scheduling may change a BF16 cold plan; identity needs proof.

Gate definitions (each row adds its specific conditions):

- G0: exact-case `--name=value` before positional files; strict numeric range/arity, no empty text, duplicates
  refused by main (replicate is the documented last-wins exception). Generate needs messages+tables+pack;
  serve needs tables+pack; load needs pack. 1..maximum readable copies and validated pack extents required.
  Numeric lists require distinct elements except batch_rows/batch_verifiers. Runtime allocation, card architecture,
  residency, prepared program shape and drain checks remain mandatory.
- T: TP switches affect the named tensor path only. TP4_EXL3 uses exactly four class-80 CMPs and the EXL3 map, and
  TP4_A4NX, TP4_FITQ and TP4_FITQ2 the same cards and their own map. A row or a gate here that names TP4_EXL3 alone
  holds for these three as well, unless the row or a refusal at the start says otherwise;
  original PP5/TP4_PRO/TP2 variants require the original pack and admitted card geometry. Inert switches do not
  force a recipe. TP admission requires generate/serve (load refuses), DSpark/hybrid (speculative>=2),
  pro_emulation=0, context>=16384, state16, reference CMP order, allocated draft_block5..7 and ordinary rows<=8.
  TP2 placements require relaxed/fast numerics. Context is a multiple16; overall TP row capacity is<=8 or>=64,
  and at most2048 with split overlap or1024 without. See `source/engine/cli/cli_policy.c`, cli_placement.c startup_placement_status,
  tensor description and `ds41f_tp_model.c` validation. Proposal depth is a separate1..7 cap.
- B: EXL3 BATCH requires TP4_EXL3, pipeline depth1 and a valid program/verifier/cost list. Multiple EXL3
  device-draft forms require batched draft rows. The distinct original_batch=1 pilot requires original TP4_PRO,
  exactly BATCH48/eight verifiers/eight slots/depth1 and every exclusion in its row; ordinary EXL3 BATCH knobs
  do not admit arbitrary original BATCH forms. Prepared geometry, verifier, workspace and engine gates remain
  authoritative. The original pilot's nonzero flag is not selected by current S axes.
- F: nonzero tails require TP4_EXL3, one chunk in flight, exact planner, full steps, wide>=1024, TC MoE and trunk
  MMA. Front/thin tails require a tail. Wide rows require a cone and supported geometry. Additional row-specific
  gates below supplement these shared gates; unrelated prefill switches need not enable tails.
- D: Target-bit evidence qualifier, not an additional raw CLI refusal. Proposal/policy/calibration/cost changes
  can alter actual target verification widths or dispatched forms.
  Classify them as draft-only only with target-bit preservation for those widths/forms and the stated recipe;
  otherwise retain conditional sum order and hold any same-bits balanced admission. Full selected-record gates
  are distinct from token-ID/text checks. S06's controlled policy0-to1 comparison changes six selected F32
  logits despite eight equal IDs and unchanged head flags; its exact target/provenance cause remains open.

Measurements retain their original binary, power, shape, prompt and recipe scope. A joint recipe gain is never
an isolated knob gain. Unmeasured means no isolated result was found in the reviewed RND logs/matrix/gap sources.
Benchmark methods and dated results are described in docs/models/deepseek_v41_flash/results/COMPARISON_MATRIX.md. No speed is extrapolated to 1M.
All seven PLAN_0.1_ALPHA section5 buckets retain their accuracy/capacity gates; axis help maps each tuple.
Unsupported exact tuples (more than one session, TP4_PRO) remain held; original exact selects its admitted
serial M1 text/C1 recipe, and EXL3 exact the one-session exact-shaping set on quantized weights (not official-exact).
No fast axis tuple selects an unqualified lossy setting.

| Name | Owner | Values | Default | Meaning | Commands | Placement / recipe | Exactness | Gates | Interactions | Measured effect / source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| --version | engine | standalone flag | absent | Print v0.0.28.1-beta, author attribution, the existing license identifier, and the processor and compiler of the build, then exit without loading a model. | standalone | no model, weights or cards | product output only | Standard descriptors and SIGPIPE handling precede output. | Startup attribution uses stderr; generated-token stdout is unchanged. | GPU-free CLI output check; no inference path or numeric default changes. |
| --card_order | engine | 0..15; comma list, at most16 | auto: all backend cards; the TP4 map splits (tp4_exl3, tp4_a4nx, tp4_fitq, tp4_fitq2) take four class-80 cards, those with the most memory, in PCI order; the five-card pipelines (pp5, pp5_a4nx, pp5_fitq2) on a machine of four class-80 cards and one class-120 card take the four in PCI order, then the class-120 card | Choose backend card ordinals in stage-fill order. | load, generate, serve | all placements/recipes | same bits | G0 | TP4_EXL3 auto-selects exactly four CMPs when omitted; explicit order must fit selected placement. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --metrics | engine | 0 / 1 | 0 | Enable Prometheus GET /metrics with stats auth/ACL; anonymous without key_file. | serve | all admitted recipes | same arithmetic; native equivalence pending | host contract | Scrapes use fixed engine counter copies; histogram updates occur at request boundaries. | source/engine/server/server_metrics.c; native overhead unqualified. |
| --live_stats | engine | 0..60000 | 0 | Print server counters at this interval in milliseconds; zero disables them. | serve | all placements/recipes | same bits | G0 | Nonzero must be >=100ms. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --reader_threads_per_copy | engine | 1..16 | 4; 16 from a safetensors folder | Allocate this many asynchronous readers per pack copy. | load, generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | Real PP5 serve loads (15 Nov 2026, from the source and three replicas, A D D A): 4 readers loaded in 16.442 and 16.399 s against 16.854 and 17.207 s with 2 (+3.58 %, spread 2.07 %), every extent digest-checked; 2 is the earlier default. From the 1214 safetensors folder (20 Dec 2026, PP5 at 1M, until /health answers): 69.0 s with 4, 61.4 with 8, 56.5 with 12, 54.7 with 16; 52.6 from the pack with 4. |
| --load_piece_mib | engine | 0..64 | 0 (16 MiB) | Read the pack in pieces of this many MiB: the PP loader's piece and staging slot, the TP host arena's chunk; 0 is today's 16 MiB. The knob wins over a storage profile's load section, a profile over the default. | load, generate, serve | all placements/recipes (PP pieces and slots; TP host chunks; TP card extents stay whole) | same bits | G0 | Every extent's digest is checked as before; 8 staging slots a card of the piece are page-locked. | source/engine/cli/cli_options.c (load_piece_mib), source/engine/storage/load/loader.c, source/engine/storage/load/tp_load.c; real PP5 serve loads (15 Nov 2026): 64 MiB was no faster than 16 MiB at 2 readers a copy (16.901 against 16.916 and 16.967 s) and slower at 4 and 8 (17.840 against 16.448 s, 18.604 against 16.474 s), so the 16 MiB default stands; on TP4_PRO, the load stage's host candidate (3 readers a copy, 64 MiB) loaded 1.54 % slower than the defaults in real serve loads (A D D A), so TP keeps 16 MiB too. |
| --tp_load_threads | engine | 0..64 | 32 | Load TP card weights concurrently; zero keeps the serial loader. | load, generate, serve | all TP placements; original or EXL3 | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; rh04: 32 workers 31.1 s versus 16 workers 33.9 s; same loaded bytes (R&D log, 4 Nov 2026). |
| --turbo_load | engine | 0..1 | 1 | Discover receipted whole packs, parts and FITQ 2.0 folders on other drives. Set 0 to use exactly the given copies. | load, generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | rh03 serve ready32.48s with replica versus47.93s single-copy and192.18s serial; receipts equal. Joint loader epoch, not an isolated storage benchmark (R&D log, 4 Nov 2026). Measured on 15 Nov 2026 with one binary: PP5 from PACK and one more copy, which turned the search off, loaded 2 copies in 29.63 s against 16.94 s from PACK alone with the search's 4; since 17 Nov the search runs beside given copies too. |
| --load_tuned_weights | engine | 0..1 | 0 | With an enabled storage profile, let its per-copy load weights pick each piece's copy (a static split kept for comparison); 0 keeps the profile's reader count and copies and lets every copy's readers steal the next piece, so a faster drive reads more. | load, generate, serve | an enabled storage profile with load tuning | same bits | held; no axis selection | Ignored without an enabled profile, whose default load already steals. | C01 characterise (9 Nov): an equal split is paced by the slowest drive, 22.1 GB/s from three drives of 13.1/10.9/7.43 GB/s; the full-pack steal against split comparison is a separate run of 9 Nov 2026. |
| --replica_external | engine | 0,1 | 0 | Include external/removable block devices in replica eligibility; network/virtual filesystems never qualify. | load/generate/serve, replicate, autotune (every stage), storage-device/room/scan, replicas create | Both startup and Engram replicas; identity and measured weights still required. | Same bytes | No implicit benchmark or copy; explicit override bypasses the saved policy. | replica_floor_percent, storage_profile | Policy only; no performance or axis promotion. |
| --replica_floor_percent | engine | 0..99 | 20 | Minimum available filesystem fraction after copying, checked before allocation and publication. | load/generate/serve, replicate, autotune (no stage, --stage=copy), storage-room, replicas create | Shared physical-device replica policy. | Same bytes | Insufficient space excludes this device; owned refused partial removed. | replica_external, storage_profile | Configurable policy; native placement gates remain held. |
| --storage_profile | engine | absolute JSON path or off | automatic configured profile when present; new behavior disabled without enabled profile | Reload the profile once at startup: a schema 3 profile's qualified load and engram sections (anemone autotune --stage=load, --stage=engram), or an earlier schema 2 profile; never benchmark at startup. | load, generate, serve | source-matched physical local devices; held until native qualification | exact bytes intended | G0; owned bounded profile, hardware identity and SHA256 replica validation | Explicit action-family CLI settings override the corresponding profile section. Missing or invalid profile retains ordinary turbo-load and all-RAM defaults. | Host reload/crash/fallback tests prepared; native and aggregate performance gates pending. |
| --engram_sources | engine | comma-separated flat pack paths | unset | Use independent immutable Engram table sources, with each source's own extent offsets. | generate, serve | PP/TP; original or EXL3 maps with explicit flat table sources | same bytes intended | held; no axis selection | Every hashing constant, table size and digest must match. Distinct admitted physical media required; source model weights are ignored. No copies created. | CPU source mapping and native qualification pending. |
| --engram_hot_set | engine | file path | unset | Hold a static hot set of n-gram table blocks in RAM and serve it like the RAM prefix (the step plan and every gather path). | generate, serve | disk Engram only, with --engram_hot_sha256 | same bytes intended | held; no axis selection | The file (engram_io_bench hot_build, from a corpus that is not the served prompts) must be a regular file of this user, opened without following links, of this pack, its tables and their sizes, with sorted unique ids within --engram_hot_mib; its blocks are read and verified against their pack digests with copy fallback at startup. Refused with all RAM. | Bench A2 (9 Nov): 512 MiB of blocks profiled on other cases cut C1 p50 26 % (mean 40 %), C2 36 %, C4 31 %, C8 and prefill flat; native gates pending. |
| --engram_hot_sha256 | engine | 64 hex digits | unset | The SHA-256 the operator or the storage profile recorded for --engram_hot_set; another file refuses. | generate, serve | with --engram_hot_set | same bytes intended | held; no axis selection | Required with --engram_hot_set and refused without it. | Binds the hot set file to its recorded digest. |
| --engram_hot_mib | engine | 1..65536 | 512 | The most RAM the static hot set may hold, in MiB; a larger file refuses. | generate, serve | with --engram_hot_set | same bytes intended | held; no axis selection | Bounds the file length and the blocks held. | Bench A2: the gain saturates at 512 MiB. |
| --engram_ram_percent | engine | auto or 0..100 | auto: 100 when the tables fit MemAvailable, else the largest whole share that fits, else 0 | Keep this percent of immutable Engram blocks resident; 50 is mixed, 0 is disk. auto compares the plan's host memory (tables, disk store, other host-only units, pinned host experts, load staging, headroom max(8 GiB, MemTotal / 32)) with MemAvailable before the load and prints it on two lines; a given percent or a storage profile's is kept, its fit printed. | generate, serve | PP/TP loaders; explicit flat table sources for EXL3 maps | same bytes intended | held; no axis selection (a capacity decision: outputs are the same at every percent) | Disk placement requires admitted local media; auto below 100 without an admitted disk copy, or a model whose own host memory exceeds MemAvailable, is refused before the load. Draft history and constants stay in RAM. | CPU byte/failure qualification; native numerical and performance gates pending. On the reference workstation the tables fit: auto is 100. |
| --engram_fit_only | engine | 0..1 | 0 | Print the Engram fit (the percent with its source, and the budget) and stop before any card is touched; disk tables it chose are prepared first (their sources admitted and scanned). | generate | all placements/recipes | product output only | diagnostic; no axis selection | Opens the pack, the n-gram constants and any chosen disk tables; exits 0 after the lines, 1 for a refused fit or disk tables that cannot be prepared. | Host diagnostic of the RAM-fit decision; no inference path. |
| --engram_cache_mib | engine | 0..32768 | 0 | Bound the disk store hot cache in MiB, rounded down to 16 blocks. | generate, serve | disk Engram only | same bytes intended | held; no axis selection | Cache buffers and metadata are fixed before serving. Nonzero with all RAM refuses. | Component only; native gates pending. |
| --engram_io | engine | 0..1 | 0 | Select serial direct reads or prepared io_uring batches of 32 blocks. | generate, serve | flat table sources on admitted media | same bytes intended | held; no axis selection | io_uring must be available with verified direct alignment; native cost unqualified. | CPU random-gather microbenchmark supports batched direct reads; paired native gate pending. |
| --turbo-nvme-engrams | engine | 0..1 | 0 | Interleave runtime block reads over distinct physical table sources. Automatic discovery of a part copy enables interleaving across the eligible table sources. | generate, serve | disk Engram with at least two admitted table sources | same bytes intended | held; no axis selection | Uses startup replicas or explicit independent table sources; no copies are created during serve. Nonzero with all RAM refuses. | Component byte/failure evidence only; multi-device native benefit unqualified. |
| --engram_step_io | engine | 0..1 | 1 serving PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2, TP4_PRO, TP4_EXL3, TP4_FITQ or TP4_FITQ2 from disk tables; else 0 | Read a step's n-gram blocks at once when its row ids are known (one deduplicated submission, on I/O threads per copy that verify each block's digest, fall back to another copy and scatter rows); 0 keeps the per-row gathers. Serving PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2, TP4_PRO, TP4_EXL3, TP4_FITQ or TP4_FITQ2 from the disk store it is the default (hybrid: spin 200 us, then sleep; pinned; four threads a copy on TP4_FITQ2 with row owners, two elsewhere); every other GPU split and generate keep 0 until measured there. | generate, serve | disk Engram only | same bytes intended | held; no axis selection | Requires disk tables (refused with all RAM). Rows from the RAM prefix and cache are served at issue. A card's visit waits only for its own tables. | Bench (engram_io_bench A1, 9 Nov): decode C1 377->142 us, C8 1635->366 us, prefill chunk 324->45 ms against today's path; native gates pending. Serving (run r2 of 9 Nov 2026, PP5, ABBA, every stream identical to all-RAM): cold TTFT 27.38 s at 131k tokens against 27.18 s all-RAM and 47.85 s per-row; decode C1 172.2 against 176.0 tok/s (per-row 170.9), C8 equal; 0.78 cores. TP4_PRO (requests 9 and 9b r2, ABBA, every stream identical): decode C1 4.6-5.9 % over per-row (on/off -2.3..-3.6 % against -6.5..-8.9 %); cold TTFT 9.87 / 35.18 s at 8180 / 32782 tokens against 9.74 / 35.08 s all-RAM and 12.63 / 37.98 s per-row. TP4_FITQ (h4s and h4s2 of 21 Dec 2026, K3 map layout_k3 36127962, three cold prompts of 53,763 / 53,764 / 53,763 tokens, texts equal in every arm): cold TTFT 14.062 / 14.072 / 14.132 s against 13.912 / 13.933 / 13.939 s all-RAM (+1.0 %) and 593.38 s per-row; 3,536,411 reads, 99.9 % within 16.8 ms. TP4_EXL3 (23 Dec 2026, 2.9 bpw map 6645f0bf of 1214, texts equal in every arm): cold TTFT 13.311 / 13.278 / 13.395 s at 53,764 / 53,765 / 53,764 tokens against 13.199 / 13.184 / 13.168 s all-RAM (+1.1 %); 7,413 tokens 2.671 s against 2.540 s all-RAM and 82.573 s per-row. |
| --engram_io_threads | engine | 1..4 | 4 on TP4_FITQ2 with row owners, else 2 | I/O threads per table copy for step I/O. A knob wins over a storage profile's enabled engram section (anemone autotune --stage=engram), the section over the default, only while tables are read from disk. | generate, serve | disk Engram with --engram_step_io=1 | same bytes intended | G0; focus axis on every split, every value empty (the --load_piece_mib precedent): its measured value comes from the storage profile's engram section | Each thread owns one ring of its copy; more threads spread the per-read kernel cost. | Bench A1: 2 a drive best of 1/2 measured (A1b scales 1-4); native gates pending. The Engram stage measures it on the host's drives (anemone autotune --stage=engram); serving A/B found the step-I/O variants within noise in tok/s at C1-C8 and in TTFT. |
| --engram_spin_us | engine | 0..100000 | 200 | Busy-poll window of a step-I/O thread after its last work, in microseconds, before it sleeps in the ring's wait. A knob wins over a storage profile's enabled engram section (anemone autotune --stage=engram), the section over the default, only while tables are read from disk. | generate, serve | disk Engram with --engram_step_io=1 | same bytes intended | G0; focus axis on every split, every value empty (the --load_piece_mib precedent): its measured value comes from the storage profile's engram section | Bounds the threads' CPU between steps; 0 sleeps at once. | Bench A1: spin and enter completion both measured; native cores per C level pending. The Engram stage measures it on the host's drives (anemone autotune --stage=engram); serving A/B found the step-I/O variants within noise in tok/s at C1-C8 and in TTFT. |
| --engram_io_method | engine | 0..2 | 0 | Choose how step I/O reads disk blocks. Automatic (0) tries io_uring then Linux AIO. Set 1 to require io_uring or 2 to require Linux AIO. | generate, serve | disk Engram with --engram_step_io=1 | same bytes intended | G0, focus axis on every split, every value empty | The knob wins over the enabled engram section. If both methods fail to start, automatic with step I/O on by default keeps per-row gathers. An explicit --engram_step_io=1 requires a working method. | Measured on this host by anemone autotune PACK --stage=engram. |
| --engram_io_pin | engine | 0..1 | 1 | With one or two threads use the first completion CPU and its SMT sibling. With more, follow successive drive queues on allowed CPUs. A knob wins over a storage profile's enabled engram section (anemone autotune --stage=engram), the section over the default, only while tables are read from disk. | generate, serve | disk Engram with --engram_step_io=1 | same bytes intended | G0; focus axis on every split, every value empty (the --load_piece_mib precedent): its measured value comes from the storage profile's engram section | Read from /proc/interrupts and sysfs at start; a copy on no NVMe drive runs its threads unpinned. | Bench A1: pinned per-drive threads 152 us C1 against 212 us for one thread; native gates pending. The Engram stage measures it on the host's drives (anemone autotune --stage=engram); serving A/B found the step-I/O variants within noise in tok/s at C1-C8 and in TTFT. |
| --engram_scan_threads | engine | 0..4 | 2 | Readers per copy of the startup digest scan of the disk Engram tables: every copy at once, each reader taking the next 16 MiB piece; when that fails, one copy at a time; 0 reads one copy after another with one reader. | generate, serve | disk Engram only | same bytes intended | held; no axis selection | Every block digest and the extent digest are computed as before (the extent digest is a sum over pieces); no unverified RAM is published. | Bench option A (9 Nov): the parallel scan of 209.7 GB in 8.5 s (24.7 GB/s) against about 30 s for one reader on copy 0; turbo launch-to-ready 60.5 s against 48.5 s all-RAM in serving (9 Nov 2026). |
| --map_reads | engine | 0 buffered;1 drop;2 direct;3 direct+drop;4 auto | 4 (auto:3 with replicas, else1) | Choose buffered/direct EXL3-map reads and page-cache eviction policy. | load, generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; rh01: modes 0/1/2 TP4 load 36.7..38.4/29.8..31.5/32.3 s; rh08 single-copy mode3 62.5 s versus mode1 45.9 s (R&D log, 4 Nov 2026). |
| --tp_load_host_threads | engine | 0..64 | 16;0 inherits TP loaders | Load the host arena with this many workers; zero follows TP load threads. | load, generate, serve | all TP placements; original or EXL3 | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; rh03:32 host workers34.616s,8 workers34.780s; rh04 chooses32 card/16 host workers after measured sweep; receipts equal (R&D log, 4 Nov 2026). |
| --tp_load_copy_split | engine | 0..2 | 2 | Choose each TP load read's copy. 2 lets either role use a drive after the other has claimed its last read. 1 uses fixed roles. Both prefer host first and cards last unless another pair reduces peak bytes on a drive under a FITQ 2.0 overlay. 0 chooses by expected finish time. | load, generate, serve | all TP placements; original or EXL3 | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Every extent is still digest-checked with copy fallback; a storage profile's load list uses 0. | rh06/rh08 with replica reads: fixed roles 29.7 versus 31.0 s soonest; joint policy, no isolated speed claim (R&D log, 4 Nov 2026). A run of 9 Nov 2026 (TP4_EXL3, fixed roles): copy 1 idle 9.3 s while copy 0 read on; the stealing default is measured in a separate run of 9 Nov 2026. |
| --tp_load_reads_per_copy | engine | 0..64 | 0 (unlimited) | Limit TP in-flight reads per copy; zero is unlimited. | load, generate, serve | all TP placements; original or EXL3 | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; rh03:limit4 36.245s,limit8 35.854s; rh01 limit2 79.957s in older epoch. No selected limit improves retained unlimited default (R&D log, 4 Nov 2026). |
| --card_memory_kept_free_mib | engine | 0..1048576 | 0 | Subtract this many MiB from each card's placement budget. | load, generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --kernel_stack_release | engine | 0..1 | 1 | 1: before the fit reads a card's free memory, the memory the CUDA driver holds for kernels' local memory goes back to the card (cuCtxSetLimit, stack size 0), and startup prints each card's free memory before and after. | load, generate, serve | all placements/recipes | same bits | G0 | No kernel of the engine has local memory: the build refuses one (--warn-on-local-memory-usage as an error), and all 2,096 kernels of the 133 modules state 0 bytes; the driver would take the memory again at the launch of a kernel that has. The kernels, launches and formats are the same. | source/engine/backend/cuda/backend_cuda.c (kernel_stack_release), source/engine/cli/cli_run.c (card_stack_released). Probe with one kernel a card, 22 Dec 2026: 148 MiB more free on a CMP 170HX, 282 MiB on the PRO 6000. PP5, 1214, six sessions of 1M, 0 -> 1: least free memory while serving 384 -> 532 MiB on the fullest CMP, 792 -> 1,074 on the PRO; two cold prompts of 53,865 tokens 20.43 / 20.44 s, six streams 313.4 / 313.2 tok/s. PP5 at its 1,024 rows: 512K 10 -> 11 sessions, 128K 24 -> 25, 64K 31 -> 32; 1M (6) and 256K (17) keep their count. TP4_FITQ, K3 map: 1M 1 -> 2 sessions (at 1,024 rows instead of 2,048), 256K 6 -> 7, elastic pool at 512K 11 -> 12, and 2,048 rows instead of 1,024 at 64K and at 256K with the elastic pool; hybrid map: no default start changes. `--concurrency=single` gains a session in ten of twenty starts (both maps, both pools, five contexts from 64K to 1M) and on the static pool keeps 2,048 rows in every one. These counts are this knob's alone: with `--fitq_layer_input_scales` the hybrid map holds two sessions at 1M too, by default. K3 at 1M, a cold prompt of 53,865 tokens: 15.60 s with the 1,024 rows of two sessions, 13.67 s with the 2,048 of `--concurrency=single`. |
| --pro_emulation | engine | 0..1 | 0 | Emulate class-80 sums on the PRO; zero uses class-120 native arithmetic. | load, generate, serve | original PP5 PRO layers; nonzero refused on TP | sum order | G0 | Native PRO outputs depend on layers placed there; emulation costs2..4x on affected PP5 PRO products. Nonzero is refused by every current TP startup path (MEMORY.md; cli_placement.c startup_placement_status). | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_code_wire | deepseek_v41_flash | 0..1 | 0 | Transport original quantized codes/scales losslessly across TP ranks. | load, generate, serve | original TP4_PRO/TP2 variants | same bits | G0; T | Refused for TP4_EXL3. Original-weight TP paths only. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --exl3_expert_parts | deepseek_v41_flash | 4 or8 | 4 | Choose four reference or eight alternate expert product parts. | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order | G0; T | Only4 or8;8 requires TP4_EXL3, numerics relaxed/fast, reference CMP order and FP32 wire. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_attention_owner | deepseek_v41_flash | 0..1 | 0 | Keep experimental TP4 attention state on its owning rank. | load, generate, serve | exact original TP4_PRO, FP32 wire | same bits | G0; T | Nonzero requires original TP4_PRO, numerics=exact and FP32 wire; other placements refuse it at startup. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_head_shards | deepseek_v41_flash | 0..1 | 0 | Shard target head products and sampling over TP4_EXL3 ranks. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits for an unchanged product form; sum order when a different head form is activated | G0; T | Nonzero requires TP4_EXL3; enables tp_draft_shards. Head-MMA activation depends on the combined head strategy. Canonical THIN uses head_shards1/head_stream1/draft_shards1 and draft_layers0. S06 holds these head flags equal and changes only draft_policy0 to1: all8 IDs agree but6 selected F32 logits differ (max about7.63e-5). Policy1 MD5ff1489cffe4194bb52fe36eef08056c9 also equals S04gxf15's older unsharded policy1 file. Neither comparison isolates the head or sharding. N confirms the stored field is the target sampler global_logit; THIN1/THIN8 and small dense-stream/eligible multirow head-MMA dispatch are concrete possible boundaries, not attribution without matching committed-token operands/kernel/arguments. Earlier target widths remain possible causes. This is not a full-vocabulary comparison or an established invariant balanced-runtime form. Current policy1 speed is unmeasured (R&D log, 5 Nov 2026 04:38; R&D log, 5 Nov 2026 05:12; R&D log, 5 Nov 2026 05:19). | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_exact_dense | deepseek_v41_flash | 0..1 | 1 | Use exact output-sharded attention dense products on the FP32 EXL3 recipe. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits (FP32 exact recipe) | G0; T | Active only TP4_EXL3 with FP32 wire; ignored on BF16/other placements. | source/models/deepseek_v41_flash/options/ds41f_options.c; xdense01: same-bits exact dense shards; isolated whole-workload speed unmeasured (R&D log, 2 Nov 2026). |
| --tp_draft_shards | deepseek_v41_flash | 0..1 | 0 | Shard draft head, Markov projection and sampler with the target head. | load, generate, serve | TP4_EXL3 THIN/BATCH | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Requires tp_head_shards=1; with batch_draft_rows also batch_wide_head=1 (without draft_layers the result card shares the batched draft's final rows and every rank verifies and cuts them itself). | source/models/deepseek_v41_flash/options/ds41f_options.c; With batch_draft_rows and no draft_layers (7 Dec 2026: TP4_FITQ on the LDLQ-encoded map, 8-session BATCH at 65536, 1024 wide rows, Fraser T=0), 1 against 0: C1 271.2 tok/s at 16.53 ms a step (259.8, 17.25), C4 aggregate 457.2 at 38.32 ms (443.7, 39.21), C8 aggregate 557.1 at 61.12 ms and 4.458 tokens a step (550.0, 61.80, 4.417); every text_sha256 equal, golden 54 at R=6 bit-equal; free MiB of ranks 0-3 at 8 sessions 2351/415/11289/415 (1399/569/11443/569). TP4_A4NX's a4nx30 map, the same cells: C1 260.1 tok/s at 16.98 ms a step (248.1, 17.80), C4 aggregate 437.0 at 38.74 ms (426.4, 39.84), C8 aggregate 546.6 at 62.32 ms and 4.443 tokens a step (539.7, 63.13, 4.437); every text_sha256 equal; free MiB 2647/725/11589/725 (1697/881/11743/881); at 2048 wide rows 4 sessions fit (3). Axis mapping: concurrency=multiple on TP4_FITQ and TP4_A4NX keeps the set's 1 in its 8-session fallback (--tp_draft_layers=0 alone; A4NX's since 7 Dec 2026, on the a4nx30 map the only route serving 8 sessions at 65536, as measured again: C1 260.7 tok/s at 16.93 ms a step, C4 444.2 at 38.49 ms, C8 563.2 at 60.95 ms, the same texts); 0 restores the old fallback. |
| --tp_draft_layers | deepseek_v41_flash | 0..1 | 0; 1 with focus=decode and in the concurrency=multiple sets of the TP4 splits of a map | Tensor-parallelize the draft model's three layers. | load, generate, serve | TP4_EXL3 THIN/BATCH | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Requires TP4_EXL3, BF16 wire, draft shards and replicated_embedding; BATCH additionally draft_rows and wide_head. | source/models/deepseek_v41_flash/options/ds41f_options.c; Measured S06/d71cd05 trueTHIN at65536, changing only layers0->1 with wide2048/pipeline2: code230.959->258.683(+12.0%), prose158.954->163.601(+2.9%), structured330.108->335.422(+1.6%)tok/s; selected8/256 and15MiaAI signatures pass. Cold3909->3904tok/s; Fraser median1379.40->1385.25ms(+5.85), worst1395.10->1390.00ms(-5.10). Strict zero-margin median gate fails; no balanced promotion or1M extrapolation. FreshTHIN mixed112self/96cross signatures pass; native decode during incomplete prefill is not observed. S10 same-source pair scheduled. Earlier probe07 5-10%C4/C8 andengab21 20.54->20.46ms remain different joint epochs (R&D log and the GNmac port's gap analysis, 2 Nov 2026; S evidence/gxf_s06_single_tp_draft_decode_summary_v1.json). S xf18 matched frozenS10/e4c188e trueTHIN2048/pipeline2 at65K: layers0->1 code230.347->258.344tok/s(+12.15%),prose158.591->163.744,structured332.793->338.442; Fraser median/worst1381.35/1390.70->1384.35/1393.90ms, strict no-worse FAIL. Full selected8/256 and15MiaAI signatures per arm pass; minfree3181->823MiB. Only code/balanced/single/decode selects1; balanced focus keeps0. Axis mapping: focus=decode gives 1; TP4_FITQ's and TP4_A4NX's concurrency=multiple sets give 0 as their 8-session fallback knob (--tp_draft_layers=0, 7 Dec 2026: the set alone holds fewer than the floor), where no other value gives the key. No layer1 1M fit or full-logit/all-width identity inference (evidence/gxf_s10_single_layers0_strict_xf18_v1.json; layers1 counterpart). |
| --tp_head_stream | deepseek_v41_flash | 0..1 | 0 | Use the dense-stream target head products. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits for an unchanged product form; sum order when a different head form is activated | G0; T | Nonzero requires TP4_EXL3. Head-MMA activation depends on the combined head strategy. Canonical THIN uses head_shards1/head_stream1/draft_shards1 and draft_layers0. S06 holds these head flags equal and changes only draft_policy0 to1: all8 IDs agree but6 selected F32 logits differ (max about7.63e-5). Policy1 MD5ff1489cffe4194bb52fe36eef08056c9 also equals S04gxf15's older unsharded policy1 file. Neither comparison isolates the head or sharding. N confirms the stored field is the target sampler global_logit; THIN1/THIN8 and small dense-stream/eligible multirow head-MMA dispatch are concrete possible boundaries, not attribution without matching committed-token operands/kernel/arguments. Earlier target widths remain possible causes. This is not a full-vocabulary comparison or an established invariant balanced-runtime form. Current policy1 speed is unmeasured (R&D log, 5 Nov 2026 04:38; R&D log, 5 Nov 2026 05:12; R&D log, 5 Nov 2026 05:19). | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --exl3_fast_products | deepseek_v41_flash | 0..1 | 1 | Use wide-kernel EXL3 products instead of the retained chain. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --exl3_wide_entry | deepseek_v41_flash | 0..1 | 1 | Run each chunk's EXL3 experts once over the full chunk. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --exl3_tc_moe | deepseek_v41_flash | 0..1 | 0 | Use GNmac-style tensor-core EXL3 routed MoE products. | load, generate, serve | TP4_EXL3 THIN/BATCH | precision up (hi/lo operands); changed sums | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; tcmoe02 matches GNmac/Curtis at6/12/36/43/48/64 rows;48-row I6401490 versus1544us. engab03 joint TC-MoE+head:163.4 versus138.6 tok/s; only11/256 target tokens agree with old recipe (GAP_ANALYSIS.md). |
| --exl3_tc_product_blocks | deepseek_v41_flash | 0..592 | 0 (retained148-block grid) | Override the two EXL3 TC-MoE product grids in THIN/BATCH programs. | load, generate, serve | effective EXL3 TC-MoE THIN/BATCH product path; FULL/WIDE unchanged; no extra placement gate | same bits | G0; T | Parser accepts0..592 for load/generate/serve, with no extra placement gate. Zero retains the existing148-block grid; positive values replace only gate/up and down grid[0] in eligible EXL3 TC-MoE THIN/BATCH programs. FULL/WIDE grids and each item's arithmetic/owners/folds remain unchanged; inert outside that prepared path. Same-bits geometry control. Current axes leave0; nonzero is a raw tuning override, not an automatically selected faster form (S main.c:751; model_v41_program.c:2935). | source/models/deepseek_v41_flash/options/ds41f_options.c; N xd06 fixed5 BATCH8/one-verifier pilot at 150 W: grids148/74/222/296 give structured318.94/279.34/322.29/323.94, code245.93/212.46/245.48/247.53 and prose156.35/134.60/156.36/157.53 tok/s. All400/95/400 selected records agree. This is an inherited pilot, not a native180W/full-serving or fresh S measurement. main 242e6ef merges the selector with default0 (retained148-block grid); no axis selects a nonzero override (R&D log, 4 Nov 2026 19:56; source model_v41_program.c:2935). |
| --exl3_expert_rotation | deepseek_v41_flash | 0 fixed chunks;1 four-way rotation;2 three-way rotation;3 three-way rotation by layer;4 four-way rotation by layer | 0 (tp4_exl3 outside the exact recipe, with the BF16 wire, --exl3_tc_moe=1 and 4 expert parts: 3; tp4_fitq2 with multiple or capture with a sum card: 4) | Rotate the routed experts' TC chunks across four ranks or three non-head ranks, per expert (1, 2) or per layer (3, and 4: level with --tp_draft_layers=1). | load, generate, serve, capture | TP4_EXL3, TP4_A4NX, TP4_FITQ and TP4_FITQ2, THIN/BATCH | sum order | G0; T | Nonzero requires TP4_EXL3's engine (TP4_EXL3, TP4_A4NX, TP4_FITQ or TP4_FITQ2), BF16 wire, TC MoE and four expert parts. TP4_FITQ2 takes 0, 3 and 4 alone: 1 and 2 mix slices of 512 and 640 columns in one layer. TP4_EXL3 runs every row but the exact one with 3 since v0.0.19 (more sessions fit; another TP sum order, so another session folder); a command whose wire, tensor-core MoE or expert parts rule it out runs with 0, as before. TP4_FITQ: both fit ladders open with 3, then 3 with --wide_rows=1024, where the base's rows hold not the sessions (never under exact); concurrency=multiple's set (BATCH) gives 3 since v0.0.16 (against thin steps with 3 every text equal, each logit within 4e-6 of its size), so a concurrency=balanced serve's BATCH rerun runs with it; a command that gives it a nonzero value itself keeps thin steps (no concurrency=balanced BATCH rerun). TP4_FITQ2: concurrency=multiple's set has 4 with the draft on all four cards. The default start (concurrency=balanced) takes that set where it holds several sessions, at 2,048 rows a chunk where those lose no session, else at 1,024; --concurrency=multiple by hand reads 1,024 rows a chunk, and 2,048 with --wide_rows=2048 beside it. Its answers are not bit-identical to those with 3; --concurrency=multiple --exl3_expert_rotation=3 --tp_draft_layers=0 is the form with 3 (4 sessions at 1M, 1,024 rows). | source/models/deepseek_v41_flash/options/ds41f_options.c; raD (13 Dec 2026, TP4_FITQ v3, 1M at 2,048 rows with --tp_draft_layers=1): 50K first token 13.49 s against 15.98 at 1,024 rows, C1 decode -5 to -7 %; rb02 rotation2 about1%30K gain with changed numerics; rotation1 OOM on old57.9GB/card recipe. Not a current fit guarantee (R&D logs, 2-3 Nov 2026). f2rotq2 (27 Dec 2026, TP4_FITQ2, the 2.60 bpw map against the original's logits, 4 at 2,048 rows minus 3 at 1,024, paired 95 % intervals): 80 prompts, KL -0.00073 [-0.00217, +0.00061], NLL -0.00043 [-0.00252, +0.00154], top-1 +0.02 points [-0.22, +0.27]; with the 58 prompts of the runs before, KL -0.00065 [-0.00143, +0.00007], NLL +0.00048 [-0.00060, +0.00155], top-1 -0.07 [-0.24, +0.09]. |
| --exl3_unrated_map | engine | 0..1 | 0 (refused: a map whose descriptor records no quality, or with no descriptor and an unlisted pack; tp4_a4nx's A4NX map is its split's opt-in) | Serve an EXL3 map with no quality record (its descriptor's quality none, or no descriptor and a pack the model does not list as established), with no quality claim. | load, generate, serve | any pack of EXL3 matrices | same bits | G0 | Selection, not a measured option: no axis maps it. The map's descriptor (<map>.descriptor.json beside its real file, tools/models/deepseek_v41_flash/convert/make_virtual_pack.py) is read and checked against the open pack, the model and the tables before anything loads; quality none is refused, naming the map, unless 1; established and recorded serve by default (a recorded capture's sha256 is checked). With no descriptor, what the open pack carries decides, whatever path or reader opened it: a pack whose header digest and size the model lists as established (the model's established EXL3 packs: TP4_EXL3's 2.9 bpw map) serves by default, any other is refused, naming its digest, unless 1. Inert for an original pack. | source/engine/formats/exl3/exl3_descriptor.c, source/engine/cli/cli_model_source.c map_descriptor_check, source/models/deepseek_v41_flash/checkpoints/ds41f_checkpoint_1017.h; no effect on the arithmetic. |
| --tp_head_mma | deepseek_v41_flash | 0..1 | 0 | Use tensor-core target-head products on the BF16 recipe. | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. With 1 a step of one row keeps the dense stream, so a thin step's last logit bits follow its row count (TP4_FITQ, 20 Dec 2026: 1.1 to 3.9 millionths higher at one row, no other token); 0 gives every row count the same bits, and a BATCH step always has 8 rows or more. | source/models/deepseek_v41_flash/options/ds41f_options.c; head01/02:48-row443 versus dense_stream4642us, relative difference<=1e-5; split-K head8 284..291us at1/6/8 rows. Changes old target numerics; not a same-bits toggle (GAP_ANALYSIS.md). |
| --tp_trunk_mma | deepseek_v41_flash | 0..1 | 0 | Use tensor-core BF16-row trunk products on the BF16 recipe. | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; relbench02 six-row wq_a16.38 versus reference21.50us; BATCH12 wq_a95.2 ->23.6us. Fixed alternate sums; old-target equality not established (GAP_ANALYSIS.md). |
| --tp_trunk_mma_fused | deepseek_v41_flash | 0..1 | 0 | Sum trunk MMA split partials inside the 64-row kernel. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj03p BATCH48: 38.44 -> 42.98 ms (+11.8%, slower), same bits (R&D log, 4 Nov 2026). |
| --tp_trunk_mma_thin_splits | deepseek_v41_flash | 0..1 | 0 | Give 64-row trunk MMA products the THIN split geometry. | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_router_mma | deepseek_v41_flash | 0 dense;1 BATCH router MMA;2 also prefill routers | 0 | Use split-K tensor-core BATCH router products (two alternate modes). | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; dense02 48-row router60.4 ->25.6us, maxscore-relative error6e-7 (other sum order); rb02 mode2 about1% 30K gain in old joint recipe (GAP_ANALYSIS.md). |
| --tp_gather_balance | deepseek_v41_flash | 0 off;1 all chunk gathers;2 wide only;3 weighted by rank width | 0 | Assign chunk index/router work to narrower expert ranks (four policies). | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rc04 mode1 Fraser1.857 ->1.914s (+3.1%, slower), IDENTICAL; ri05 mode3 30K8.488 ->8.598s (+110ms), identical (R&D logs, 2-4 Nov 2026). |
| --tp_pool_chunk | deepseek_v41_flash | 0..1 | 1 | Prepare pooled entries/keys before chunk-slab scans. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rc02ab 30K prefill 9.828 -> 9.430 s; same bits (R&D log, 2 Nov 2026). |
| --tp_pool_gather | deepseek_v41_flash | 0..1 | 1 | Partition pooled-source compressor rows over ranks and gather results. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri01 same bits; standalone speed unmeasured (R&D log, 4 Nov 2026). |
| --tp_router_first_whole | deepseek_v41_flash | 0..1 | 0 | Compute first-half router rows on every rank without gathering. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri01 with joint/dead/pool:30K +54ms, Fraser neutral; identical, kept off (R&D log, 4 Nov 2026). |
| --tp_sum_1024 | deepseek_v41_flash | 0..1 | 1 with --tp_sum_card, else 0 | Use the fifth card for 1024-row WIDE fronts including those beside writers. Zero turns off only these fronts. Merged widths follow --prefill_join_tail. | load, generate, serve, capture | TP4_FITQ2 with --tp_sum_card and split halves | changes bits with bits 4 and 8 of --prefill_fast_math, none without them; a saved session is taken up only by a start with the same value | G0 | One extra graph using the existing arenas. Selected fast math also applies at 1024 rows. | Experimental. See docs/USAGE.md. |
| --tp_sum_card | deepseek_v41_flash | 0..15 | omitted | Use a separate card for the front sums, residuals, norms, Engram gates and router. | load, generate, serve, capture | TP4_FITQ2, split 5, one WIDE graph per rank | same bits | G0 | Use an idle SM120 by visible ordinal. Peer writes, step graphs and one chunk in flight are required. The card takes 2048 or 4096 rows and at most 1024 beside writers. Defaults to --tp_engram_split=1, --wide_rows=4096, --tp_router_gather_rows=4096 and --tp_sum_1024=1. Adds --concurrency=multiple outside capture. Explicit options win and are checked. | Four CMPs and one PRO, map 2.60, 2048 rows. Cold 60K fell from 9957 to 9154 ms. At 4096 rows, adding the fifth card cut 9212 to 8637 ms and raised energy over all five cards from about 5564 to 6140 J. See docs/USAGE.md. |
| --tp_router_gather_rows | deepseek_v41_flash | 32..2048, TP4_FITQ2 32..4096 | 1024, TP4_FITQ2 2048, 4096 with --tp_sum_card | Gather a half's router rows, a quarter a rank, from halves of at least N rows. | load, generate, serve, capture | TP4 split-pipeline wide programs | same bits | G0; T | Smaller halves score every row locally. TP4_FITQ2 uses local scoring at 1,024 rows per half. With --tp_sum_card the halves of a 4,096-row step also score locally. TP4_FITQ fit ladders can set 512. | TP4_FITQ2 2.60, 1M, 29 Dec 2026, two starts each, 59,971 tokens in 10,119 ms at 2048 and 11,207 ms at 1024. source/models/deepseek_v41_flash/options/ds41f_options.c; pf29 (TP4_EXL3): 512-row halves +0.9 %, 1,024 -1.1 %; t3a (TP4_FITQ v3 map, 256K, --wide_rows=1024, 1 session, 13 Dec 2026): 512 gave 50K 14.70 s against 14.81 s on the same binary (-0.7 %), probe50k text equal; t5p (512K at the fit rung, ABBA): 14.59 / 14.56 s against 14.74 / 14.74 (-1.1 %), probe50k equal. |
| --exl3_tcp_two_blocks | deepseek_v41_flash | 0..1 | 1 | Launch prefill TC MoE products at two blocks per multiprocessor. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T; golden release54 R=6 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. A FITQ map's GEMMs take two blocks only with --fitq_prefill_row_sums=1 (their _rs_b2 forms: 128 registers, no spill); with 0 they keep one. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri03 2048-row product call -15%, Fraser first token -17 ms; same bits (R&D log, 4 Nov 2026). FITQ (CMP 170HX card test, 7 Dec 2026): the _rs_b2 forms' whole output memcmp-equal to the one-block forms' at rows 512, 1,024 and 2,048, intermediate 640 and 512, K2/K2.5/K3; a prefill call at intermediate 640, 2,048 rows, K2/K2.5/K3 8846/8808/9090 us against 11609/11519/10412 at one block, 512 rows 3697/3745/3919 against 5660/5654/4781. TP4_FITQ on the LDLQ-encoded map, the 253,477-token prompt at a 393,216-token context: --wide_rows=2048 63.16 s, 4013 tok/s (one block: 65.83 s, 3851 tok/s), --wide_rows=1024 71.51 s, 3545 tok/s (76.25 s, 3324 tok/s), the same text; the 2.7K-token Fraser prompt's TTFT at 64K 1388-1392 ms (1437-1452), at 1M with --wide_rows=1024 1563-1575 ms (1626-1635), the same texts; golden release54 R=6 captures byte-identical to the reference set (324 data files and cases.jsonl). |
| --exl3_tc_form | deepseek_v41_flash | 0 FP16;1 I8X2;2 I8;3 I8_SPLIT | 0 (tp4_a4nx, tp4_fitq and pp5_a4nx: 1, I8X2) | Choose the decode TC MoE's B operand: FP16 or an experimental INT8 activation form. | load, generate, serve | TP4_EXL3, TP4_A4NX and TP4_FITQ THIN/BATCH with --exl3_tc_moe=1: A4NX layers without --exl3_expert_rotation, FITQ layers with it too (their 640- and 512-column experts a call each); PP5_A4NX's A4NX layers always (no --exl3_tc_moe), 0 or 1 alone (2 and 3 refused: its full intermediate takes FP16 or I8X2); FP16 elsewhere | lossy (INT8 activations, step peak/127; I8X2 two INT8 terms) | G0; T | Experimental; no axis maps it. Every other layer keeps FP16; an INT8 form is never paired (the short forms run under --batch_tc_paired); u8 x s8 IMMA with exact s32 sums; 3 equals 2 bit for bit (a FITQ layer runs 3 as 2). Prefill (TCP) has knobs of its own: --fitq_prefill_form on FITQ, --exl3_prefill_form on mul1; elsewhere it keeps FP16. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/models/deepseek_v41_flash/builder/ds41f_program_experts.c; A4NX product slice (1 Dec 2026): against mul1 at the same width FP16 1.32x, I8X2 1.62x, I8 1.71x, I8_SPLIT 1.73x; I8 products 1.30-1.47x over FP16 at 64 rows. On TP4_A4NX, I8X2 its default (1-2 Dec 2026): golden release54 at R=6 NLL 0.159080 against FP16 operands' 0.159054, top-1 94.31 % against 94.35 %; golden 435 top-1 93.89 % with FP16 operands (the A4NX map's loss); 4 x 1M decode 245.6 tok/s in all on BATCH. |
| --fitq2_original_from | deepseek_v41_flash | 1..40 | 40 (none); pp5_fitq2: 32, or 40 with a folder of 3 bits a weight or more | On a split of a FITQ 2.0 folder, the first layer whose routed experts keep the original weights, to the last one. | load, generate, serve | tp4_fitq2, pp5_fitq2 and pp4_fitq2 only. Other splits refuse even an explicit 40 | lossy (fewer layers from the folder: closer to the original weights) | G0 | PP5_FITQ2 follows the folder unless given a value. At 2.60 bits a weight the PRO keeps the original experts from layer 32. At 3.25 all 40 layers use the folder, including those on the PRO. Keeping more original layers leaves less room for sessions. | source/models/deepseek_v41_flash/options/ds41f_options.c fitq2_original_from, source/engine/cli/cli_fitq2.c units_choose. |
| --fitq2_dense | deepseek_v41_flash | 0..3 | 0 | On a split of a FITQ 2.0 folder, 1: take attention, the shared experts, the n-gram projections, the index keys, the embedding and the head from the folder too; 2: every shared expert, and of the others the matrices the folder has in fewer bits than the original; 3: only the latter. | load, generate, serve | tp4_fitq2, pp4_fitq2 and pp5_fitq2; refused, named, elsewhere | lossy (every matrix of the folder's codes: farther from the original weights) | G0 | The norms, the routers and the draft stay the original pack's, which is still needed; the n-gram tables have --fitq2_tables. With 1 the embedding, the head and the index keys become bfloat16 rows while they are read, and a plain8 matrix takes the room of the original's: 2 leaves out all of these and saves the same memory. A shared expert's three matrices always come from one source, so 2 takes one also where a matrix of it is `plain8`. PP5_FITQ2 with the 2.60 bpw map holds 19 sessions of 1M with 1 and --decode_lane=0, 18 with the default lane, as without this option (the serve's own fit, 27 Dec 2026). No axis sets it. | source/models/deepseek_v41_flash/options/ds41f_options.c ds41f_fitq2_dense, source/engine/cli/cli_fitq2.c units_choose, source/engine/library/fitq2/fitq2_dense.h. |
| --fitq2_tables | deepseek_v41_flash | 0..1 | 0 | On a split of a FITQ 2.0 folder, serve the n-gram tables from the folder too, their rows in its code (fq6 in the 2.60-bit map: 194 bytes a row in place of 264), made into values on the card that reads them. | load, generate, serve | tp4_fitq2, pp4_fitq2 and pp5_fitq2, with every table in host memory (--engram_ram_percent=100 or auto's fit); refused, named, elsewhere | lossy (the folder's rounding of the original rows) | G0 | 139.5 GiB of host memory in place of 195.3; on disk the folder's two shards with the tables (149.0 GB, not needed with 0) come on top of the original pack. Farther from the original weights: on 28 prompts of 2,049 to 4,645 tokens PP5_FITQ2's KL is 0.0430 in place of 0.0409, a prompt +0.0021 (95 % interval +0.0004 to +0.0040), on the 54 golden prompts TP4_FITQ2's 0.0164 in place of 0.0160, +0.0008 (+0.0001 to +0.0016), PP5_FITQ2's the same (28 Dec 2026). A chunk of 1,024 rows on PP5_FITQ2 is about 1 ms of 172 shorter. For a machine with less host memory. Tables on disk stay the original pack's: refused with an --engram_ram_percent below 100. No axis sets it. | source/models/deepseek_v41_flash/options/ds41f_options.c ds41f_fitq2_tables, source/engine/cli/cli_fitq2.c units_choose, source/engine/library/fitq2/fitq2_table.h. |
| --fitq2_fast | deepseek_v41_flash | 0..239 | 111, on TP4_FITQ2 239 | On a split of a FITQ 2.0 folder, a sum of bits: 1 a step's experts by their fast launches, 2 a prompt chunk's, 4 a step's shared expert beside the routed ones (pp5_fitq2; behind them without), 8 steps of 9 rows and more by launches of their own (tp4_fitq2, with 2; a chunk's without), 32 steps of 8 rows by the kernels of exactly their codes or of those from five bits on (with 1; without, by those of a few codes each), 64 a matrix read once for all of a step's rows (not on the 2.60-bit map: original layers), by pp5_fitq2's PRO in steps of 8 rows in the layers of fq3 to fq4 (with 1; once a route without), 128 short runs for prompt tiles on class 80 (with 2; by default on tp4_fitq2); 0 the plain launches, one behind the other. 16 is no bit of the sum and is refused. | load, generate, serve | tp4_fitq2, pp4_fitq2 and pp5_fitq2 | same bits | G0 | For finding a fault: the plain launches are the reference of the fast ones. No axis sets it. A step on a card with no room for its blocks takes the plain launches at every value. The matrices of --fitq2_dense run their fast launches with every value but 0. | source/models/deepseek_v41_flash/options/ds41f_options.c ds41f_fitq2_fast, source/models/deepseek_v41_flash/builder/ds41f_program_experts.c. Bit 64 on PP5_FITQ2 with the 3.25 bpw map, 16 sessions of 1M, --fitq2_fast 47 to 111 (f2jobs2, 28 Dec 2026, open window, two starts each): twelve users together 601.9 to 630.5 tok/s, eight 580.2 to 600.3, four 450.7 to 456.7, one user's three texts 21.313 to 21.108 ms a round, all answers equal. |
| --routed_first | deepseek_v41_flash | 0..1 | 1 on PP5_FITQ2 and TP4_FITQ2's BATCH, else 0 | Where a step's shared expert runs beside the routed ones, give the card to the routed experts' launches first; the shared expert takes the room they leave. | load, generate, serve | TP steps with --tp_graph_branches; a pp5_fitq2 step with --fitq2_fast=4 | same bits | G0 | No effect with --tp_front_branch=2 or where the two run one behind the other. TP4_FITQ2 BATCH, 4 sessions of 1M, chunks of 2,048 rows (f2routed1, 27 Dec 2026, open window, two starts each): one user 165.1 to 169.8 tok/s (15.24 to 14.83 ms a round), four users together 384.3 to 381.1, a little less in every run; the same answers. 0 takes it back where several users at once matter more. PP5_FITQ2 with the 3.25 bpw map, 16 sessions of 1M, chunks of 1,024 rows, --decode_lane=5, --fitq2_fast=47 with it against 43 without (kern2, 28 Dec 2026, open window, four starts each): one user 115.5 to 118.9 tok/s (19.42 to 18.86 ms a step), four users together 269.4 to 276.4, three beside a cold 60K 187.7 to 187.5, five 225.4 to 226.3; a 60K alone 5,812 to 5,811 tok/s; the same answers. With the 2.60 bpw map both values are taken over from there, not measured. Other splits and thin steps: not measured in the engine, so 0; blocks of the same number and size on one CMP card: 176.4 to 168.3 us a layer. | source/models/deepseek_v41_flash/builder/ds41f_program_experts.c side_branch_mark. |
| --step_shell_kernels | deepseek_v41_flash | 0..127, a sum of bits | 1 on TP4_FITQ2's BATCH, 32 on PP5, PP5_FITQ2 and PP4_FITQ2, else 0 | Which launches outside the routed experts a decode step runs by kernels of fixed shapes. On a TP split's BATCH: 1 a step of 8 rows: the attention's trunk products and its core's values; of a step of 12, 16 or 24 rows, 2 the trunk products (at 24 their reduction too), 8 the router and the pooled layers' index projections; of every step of more than 8 rows, 4 the attention core's values, 16 the index scans, at most 256 segments a slab; 64 the draft's products of quantized rows (wq_a with wkv to 40 rows, wo_b to 20) where two sessions or more draft, five rows each. On a pipeline: 32 a step of 8 rows, each decoder layer's products (wq_a with wkv, wo_a, wo_b with the site's post, the shared expert's two). 0 the general kernels. | load, generate, serve | a TP split's BATCH and a pipeline's steps of 8 rows, on CMP cards. The start names a mask, or a part of one, that finds no step: bit 32 on TP, the others on a pipeline, any on TP without BATCH | same bits | G0 | The general kernels are the reference of the others and stay in every other step. A step of another row count, a shape that is not listed and a card without the kernel take the general one. | source/models/deepseek_v41_flash/builder/ds41f_program_step_shell.c; TP4_FITQ2, 2.60 bpw, 1M of context, one user behind 5,000 tokens of prose at temperature 0, 28 Dec 2026: a round 14.80 and 15.03 ms with 1, 15.33 with 0. Bits 2 to 64 are faster launch by launch and not shown in a step. |
| --spread_prompt_layers | deepseek_v41_flash | 0 / 1 | 0 | Faster prompts, slower answers beside them: cut PP5_FITQ2's layers so that cards 0, 1 and 2 share out layers 0 to 19, which every chunk of a prompt runs; the default's cuts have 16 to 18 of them on cards 0 and 1. | load, generate, serve | PP5_FITQ2 without a --layout; refused, named, on the other splits | same bits with 40 layers from the folder; with 32 the PRO runs layer 31 too, so its results differ in their last bits and the kept sessions have a folder of their own | G0 | By the folder and --fitq2_original_from the cuts S32, S40 or SW40 in place of F32, F40 or W40, whose sessions of 1M they hold (18, 22 and 16); any other layer count, and a map of 3 bits a weight or more with 32, keeps its cuts, and the start names those it takes. Card 0 has the last layers before the PRO's too, so a decode step visits it twice and waits there behind a prompt. No axis sets it. Two or more starts each at 1M (28 Dec 2026), 0 -> 1. 3.25 bpw map, 40 layers: a cold prompt of 60K tokens 5,770 -> 6,447 tok/s; four users 254.3 -> 244.3 tok/s together; three beside a 60K prompt 128.9 -> 79.4, the longest gap between tokens 74 -> 241 ms. 2.60 bpw map, 40 layers: 5,918 -> 7,135; 326.7 -> 273.9; 127.4 -> 75.9, 82 -> 149 ms; 32 layers: 5,821 -> 6,455; 260.5 -> 230.2; 125.9 -> 79.7, 77 -> 105 ms. | source/models/deepseek_v41_flash/options/ds41f_options.c map_tail_layouts; test: ds41f_placement_test. |
| --fitq_decode_k_order | deepseek_v41_flash | 0 fragment;1 natural;2 lane tiles;3 lane stream | 3 | Choose the k order of FITQ's I8X2 decode TC MoE products: the lane stream (lane tiles over the trellis repacked in place at load, a warp's loads 512 contiguous bytes), lane tiles (a lane decodes a whole tile into m16n8k32 MMAs), the natural order that decodes each trellis step once, or the fragment order. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers at --exl3_tc_form=1 (tp4_fitq's default); the lane stream also the BF16 ring (--tp_wire_bf16=1); the fragment order elsewhere | same bits in decode (exact s32 sums in any k order); prompts in chunks of more than 64 rows: --fitq_prefill_form's 1 with 3 alone, its 0 with 2, 1 and 0 | G0; T; golden release54 R=6 | The default on every axis (no axis changes it); 2, 1 and 0 are the fallbacks. At the default, a TP4_FITQ command that misses a lane stream condition takes lane tiles (2) and names the unmet condition in a startup line; an explicit 3 there refuses to start; other maps never read the knob. The lane stream rewrites the FITQ layers' trellis words in place once a load, after the load digests (no extra memory), and the prefill (TCP) reads the stream too, the same bits. The operand values, activation and combine are the same; the products' A decode and B byte order change, and lane tiles' operand bytes take the natural order. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tc.cuh; CMP 170HX card test products (gate/up + down a launch), 8 rows K2/K2.5/K3 158.0/170.3/172.5 us (natural 176.0/187.7/180.3), 64 rows 692/802/946 us (natural 906/970/1075), 1 row 24.3/25.0/25.9 us (natural 30.0/32.7/32.9); TP4_FITQ on the LDLQ-encoded map Fraser T=0 C1 272.6 tok/s, 17.67 ms a step (natural 266.3, 17.73), BATCH C4 436.5 tok/s, 38.54 ms (natural 427.3, 39.06), C8 542.0 tok/s, 61.54 ms (natural 532.3, 63.49); golden release54 R=6 captures byte-identical at 2, 1 and 0 (6 Dec 2026). Lane stream (7 Dec 2026): card test products 8 rows K2/K2.5/K3 155.8/168.6/173.2 us against lane tiles' 161.3/170.6/181.0 in the same run, 64 rows 675.4/771.0/871.8 against 680.8/801.5/945.6; at 1 row the card test's stream copies sit in another region than every other timed call's words and alternate samples switch region (K3 gate/up 18.8-19.7 us after a switch, 16.1-16.5 after itself, lane tiles 16.5-17.3 never switching); TP4_FITQ on the LDLQ-encoded map Fraser T=0 C1 17.48 ms a step (lane tiles 17.67, every rep faster), 267.6 tok/s at 4.68 tokens a step (272.6 at 4.81: per-rep cache-bust nonces, different inputs), BATCH C4 440.3 tok/s, C8 554.9 (lane tiles 436.5, 542.0); golden release54 R=6 captures byte-identical at 3. |
| --fitq_decode_two_blocks | deepseek_v41_flash | 0..1 | 1 | Launch FITQ's lane-stream decode TC MoE products at two blocks per multiprocessor. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers where --fitq_decode_k_order is 3 (the lane stream); the other k orders and maps never read it | same bits (each item's MMAs and sums in the same order) | G0; T; golden release54 R=6 | The default on every axis (no axis changes it); 0 is the fallback. The products' _i8x2r_b2 forms run a pass of each item a loop's turn (B a pass ahead in a second register set) and keep the item's epilogue state in a per-warp shared slot across the passes, within 128 registers (123-128, no spill), so two blocks of eight warps share a multiprocessor: sixteen warps against eight, the gate/up items of a row (960) in one round. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tc.cuh; CMP 170HX card test (7 Dec 2026): every row count's output memcmp-equal to the fragment order's (183 identity lines, 39 at two blocks); products (gate/up + down, nsys, after themselves) K2/K2.5/K3 at 1 row 22.1/24.7/25.4 us against one block's 24.1/24.4/26.2, 8 rows 129.0/150.6/152.8 against 158.3/172.4/176.5, 64 rows 698.7/795.1/956.1 against 678.0/810.6/928.3 (one block after two blocks 787.9/921.7/1059.8); the decode call (operands to combine, event medians in one pair) at 8 rows 170.0/188.4/195.6 us against 199.7/213.0/219.1, 64 rows 853.0/987.1/1078.3 against 941.1/1080.3/1170.4; at 8 rows K2 (ncu) warps a scheduler 3.8 against 2.0, eligible 1.20 against 0.58, DRAM 964 GB/s against 809. TP4_FITQ on the LDLQ-encoded map Fraser T=0 C1 (ABBA, nonces 0-2, the same texts) 270.0 tok/s at 64K (one block 267.9), 268.4 at 1M (266.6); BATCH C4 449.6/452.9 tok/s (446.3/447.6), C8 547.1/550.0 at 4.38/4.43 tokens a step (551.8/552.3 at 4.42/4.47); golden release54 R=6 captures byte-identical to the reference set (324 data files and cases.jsonl). |
| --fitq_decode_pointer_passes | deepseek_v41_flash | 0..1 | 1 | Run the passes of FITQ's two-block lane-stream decode TC MoE products at running pointers. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers where --fitq_decode_k_order is 3 and --fitq_decode_two_blocks is 1; one block, the other k orders and maps never read it | same bits (each item's MMAs in the same order, exact integer sums) | G0; T | The default on every axis (no axis changes it); 0 is the fallback. The products' _i8x2r_b2p forms load each pass's words and B at running pointers a pass's stride on (no address from the pass index), run every pass in a loop of a constant count (the last pass loads its own words again: no predicate), hold B in each buffer in turn at two passes a turn where that fits 128 registers with no spill and runs faster (even pass counts at K2 and K3, K3's two groups; one pass a turn elsewhere) and sum each B column's bytes by dp4a (no all-ones MMA), within 128 registers (122-128, no spill). | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tc.cuh; sm_80 SASS (7 Dec 2026): a one-group pass of 256 weights a lane K2/K2.5/K3 278/297/298 instructions (t40 K3 290) against _i8x2r_b2's 307/340/344, a two-group pass 172/203/181.5 against 172/218/185 (K2's odd counts at one pass a turn: 289 and 179); every other kernel's SASS unchanged. CMP 170HX card test (7 Dec 2026): every row count's output memcmp-equal to the fragment order's (414 identity lines, 18 with the pointer passes); sustained products (gate/up + down, back to back) K2/K2.5/K3 at 1 row 24.6/26.7/27.0 us against _i8x2r_b2's 24.7/27.2/29.4, 8 rows 152.9/178.2/193.7 against 155.7/183.8/198.4, 64 rows 812.3/926.3/1113.3 against 825.3/957.6/1131.2; the decode call (operands to combine) at 8 rows 170.5/188.5/202.7 against 173.2/195.6/208.0, 64 rows 861.9/969.3/1160.5 against 873.7/1005.1/1177.5. |
| --fitq_decode_lean_items | deepseek_v41_flash | 0..1 | 1 | Run the pointer passes' FITQ decode TC MoE products with lean items. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers where --fitq_decode_k_order is 3, --fitq_decode_two_blocks is 1 and --fitq_decode_pointer_passes is 1; elsewhere never read | same bits (each item's MMAs in the same order, exact integer sums, the same rounding steps) | G0; T | The default on every axis value of every split (no axis changes it); 0 is the fallback (the pointer passes' own epilogue). The products' _i8x2r_b2pl forms split each item's epilogue between a hi lane and its lo partner: each finishes every second output pair of both halves from one 32-bit exchange a sum (254 hi + lo as one integer, the planes' choice a select on the lane's predicate, the quad read again from %laneid so no lane constant is held across the items' loop), the halves' pair one 8-byte store; the pointer passes' own epilogue exchanges each plane's 64-bit value and stores from the hi lanes only. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tc.cuh, source/engine/library/exl3/kernel_exl3_tc_moe.cuh; sm_80 SASS (9 Dec 2026): every other kernel's SASS unchanged (the 18 _b2pl entries new), 120-128 registers with no spill, a kernel's instructions K2/K2.5/K3 2296-2752/2400-2408/2720-2824 against _i8x2r_b2p's 2960-3424/3064/3392-3496. CMP 170HX card test (9 Dec 2026): every row count's output memcmp-equal to the fragment order's (501 identity lines, 18 with lean items); sustained products (gate/up + down, back to back) K2/K2.5/K3 at 1 row 24.2/24.7/26.1 us against _i8x2r_b2p's 24.9/26.8/27.3, 8 rows 148.8/173.7/190.1 against 154.5/179.1/194.8, 64 rows 797.6/913.7/1098.8 against 823.5/932.2/1121.6 (16 and 32 rows 1.2-3.2 % faster; mJ lower in every cell); the decode call at 8 rows 163.6/184.2/198.9 against 171.4/190.1/204.5, 64 rows 846.3/956.3/1147.4 against 864.6/974.5/1171.3; ncu K2.5 gate/up 15.30M instructions against 16.39M at 8 rows, 70.24M against 73.23M at 64. |
| --fitq_decode_activate_ahead | deepseek_v41_flash | 0..1 | 1 | Run the short lane-order FITQ decode TC MoE activations of a call of at most 74 pairs ahead. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers where --fitq_decode_k_order is 2 or 3 (lane tiles, the lane stream), at a call of at most 74 routed pairs (rows x 6: 12 rows) on its short forms; elsewhere never read | same bits (the same additions in the same order) | G0; T | The default on every axis value of every split (no axis changes it); 0 is the fallback (the base activations). The _i8x2l_a forms scan the job table in each warp for its own pair (no shared slot, no barrier pair) and load all 16 gate/up slices' partials at once (the base: 8 a chunk), at one block a multiprocessor by launch bounds so that ptxas holds them in registers (at most 204, no spill). Calls of more than 74 pairs (a pair a multiprocessor: past it some take two in turn) and the long forms keep the base activations (the base entries byte-equal to theirs without the knob): there the resident blocks pay (the long form ahead at 384 pairs took 40.6 us against 33.6). | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/exl3_tc.c, source/engine/library/exl3/kernel_exl3_tc.cuh, source/engine/library/exl3/kernel_exl3_tc_moe.cuh; CMP 170HX (10 Dec 2026): the FITQ card test's output memcmp-equal to the fragment order's (90 identity lines, 18 with the activations ahead); nsys K2.5 activation ahead 7.14 us at 1 row against 8.74, 12.45 at 8 rows against 15.52, 14.46 at 10 rows against 17.38, 15.84 at 12 rows (72 pairs) against 18.69, 26.05 at 13 rows (78 pairs: past a pair a multiprocessor) against 20.58 and 25.09 at 14 rows against 20.16; the decode call (lean items, pointer passes, shared operand rows; two runs each, alternated) K2/K2.5/K3 at 1 row 38.5/40.6/39.2 us against 39.2/41.5/40.9, 2 rows 55.3/63.5/67.8 against 56.7/65.7/69.1, 4 rows 91.5/100.3/107.7 against 93.7/102.3/109.8, 8 rows 152.1/169.9/183.3 against 154.8/170.9/184.4, 12 rows 210.1/239.6/271.0 against 211.0/239.1/271.8 (sustained calls of 10 rows or more run at the power cap); from 13 rows the base entries, within -0.4 to +0.4 %, and ahead at 13 and 14 rows +0.1 to +0.8 %, hence the bound at 74 pairs. |
| --fitq_decode_integer_sums | deepseek_v41_flash | 0..8 | 0 | Sum the FITQ decode TC MoE gate/up slices of each scale group as exact integers, finished once a group in FP64 (2: the down's whole intermediate too, finished once in FP64 by the combine; 3 and 4: 1 and 2 with a gate/up form chosen for each call's rows and width, the same bits; 5: 3 with the TensorFold port's FP32 down sums at every row, 7's bits; 6 to 8: 3 with one port node at every row, research). | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers at --fitq_decode_k_order=3 with the pointer passes, lean items and shared operand rows (--fitq_shared_operand_rows 1 or 2 on a layer whose gate and up suh are all equal) (short and long forms); down keeps its slice partials; elsewhere never read | precision up (one rounding of an exact sum a scale group instead of an FP32 rounding a slice: not the same bits) | G0; T | Default 0 everywhere but TP4_FITQ's exactness=fast with category=code, which gives 5 (lossy, measured below); 0 is the fallback. A scale group's slices share one step (the short row's one group of 16 slices, the long row's four groups of 2): the lean items reduce each slice's integer sum into an int64 per output and group (red.add.u64, zeroed by the _sx operands) and the _x/_ax activations read one int64 per group instead of the FP32 partials, each times its group's step, summed in group order. The short forms of 4 rows or more (P2-s4) take four-slice items that store each output's int64 plainly (_b2pl_sp, the _s operands: nothing to zero) and the _xp/_axp activations; the same integers, the same bytes as the reductions. 2 (research L5, EXL3_TC_LEAN_INTEGER_DOWN) also runs the lean down items over every slice of the intermediate (2 short, 1 long), their int32 sums and dp4a column parts running on across the slices, and stores one int64 an output (_b2pl_dx); the combine's _x entries finish it once in FP64 (the pair's step times the output's FITQ row scale over 256, exact, one rounding) before H128 and svh. 3 (research TABLE2, EXL3_TC_LEAN_P2_TABLE2) and 4 (EXL3_TC_LEAN_P2_TABLE2_INTEGER_DOWN) pick each call's short gate/up form by its rows and width (I11 at one row, the plain block ranges at two and three, the four-slice plain stores, the quad spread and the spread ranges above; long _spa), with 1's and 2's integers and bytes. 5 (research PORT_BANDS, EXL3_TC_LEAN_PORT_BANDS) is 3 with 7's down arithmetic at every row, batch-invariant (qs17d: bands of different arithmetic changed a row's bits with the call's rows): 7's down from 4 rows on (qs16: 12 of 12 cells faster, exl3_tc.c TC_PORT_DOWN_ROWS), under it the slices' own stores and the combine _s2f rounding the same FP64 sum once to FP32. P1's FP32 activation (a tie) is not in it. The ported operand rows (50, 51) and combine (52) never led and were removed. 6, 7 and 8 (research: the dev scores' bound for a node's bands, their calls at most 8 rows) are 3 with one port node at every row: 6 the FP32 activation (49), 7 and 8 the short lean down's two slices summed in FP64, rounded once to FP32 (P4f, 55) or bf16 (P4b, 56), one value a route output for the combine's _s1 (_s1_b). | source/models/deepseek_v41_flash/options/ds41f_options.c, source/models/deepseek_v41_flash/builder/ds41f_program_experts.c, source/engine/library/exl3/exl3_tc.c, source/engine/library/exl3/kernel_exl3_tc.cuh, source/engine/library/exl3/kernel_exl3_tc_moe.cuh; heldout_dev_v1 (14 Dec 2026; TP4_FITQ at 6 rows on fitq_v3, 707,735 positions, against 0): 3 KL -0.000124 [-0.000429, +0.000170], NLL -0.000913, top-1 -0.040 points; 5 KL -0.000099 [-0.000387, +0.000213], NLL -0.001600, top-1 +0.001. CMP 170HX at 150 W (qs16, K2.5/K3 call us, pointer 55 (5's down) against 33 (3's form before P4s)): r4 -1.04/-1.94, r16 -4.71/-4.48, r48 -11.53/-13.62, r64 -12.85/-14.50; under 4 rows 5 keeps the slices' stores, one FP32 rounding in the combine; values 0-5 give a row the same bits at every row count (qs18d). The module is sm_80's alone. |
| --fitq_decode_down_stash | deepseek_v41_flash | 0..1 | 1 | Store the short FITQ decode TC MoE lean down's partials of the row table's forms in calls of 8 rows or more staged through shared memory, in whole 16-byte stores. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers at --fitq_decode_integer_sums=3 (the row table, EXL3_TC_LEAN_P2_TABLE2) with shared operand rows, the short lean down of 20 steps a slice at one width, at a call of 8 rows or more; elsewhere never read | same bits (the same values in the same places) | G0; T | The default on every axis value of every split (no axis changes it); 0 is the fallback (EXL3_TC_LEAN_P2_TABLE2_PLAIN_STORES: each lane's own float2 stores, 33 before qs16). The _ds entries (research P4s, pointer 54) stage each warp's 512 finished values a stretch in shared memory and store them as whole rows of float4 (the lanes' float2 stores took 4.1x the partials' bytes in L2 writes, ncu21). Under the 29 Oct owner rule (an identical path not slower is the default, even in noise) it runs where its call time was not slower: 8 to 64 rows, both widths (exl3_tc.c TC_DOWN_STASH_ROWS). | source/models/deepseek_v41_flash/options/ds41f_options.c, source/models/deepseek_v41_flash/builder/ds41f_program_experts.c, source/engine/library/exl3/exl3_tc.c, source/engine/library/exl3/kernel_exl3_tc.cuh; CMP 170HX (13 Dec 2026, qs16, 4 cards, call median over 2 cards a width, K2.5/K3, us against 33): gate 16 of 16 cells bit-identical (r1 to r64); 1 row -0.16/+0.40, 2 +0.16/+0.14, 4 +0.13/+0.10, 8 -0.20/-0.54, 16 -0.85/-0.12, 24 -0.08/-1.04, 48 -1.42/-3.19, 64 -3.29/-2.61; energy within 1 % but at K3 64 rows (-1.9 mJ). |
| --fitq_decode_half_activation | deepseek_v41_flash | 0..1 | 1 | Run the short FITQ decode TC MoE lane activations of plain and quad sums of the row table's forms in calls of up to 4 rows two warps an H128 block. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers of lane tiles or the lane stream at --fitq_decode_integer_sums=3 (the row table, EXL3_TC_LEAN_P2_TABLE2) with shared operand rows, the short I8X2 lane activations of plain or quad sums without prefetch, at a call of up to 4 rows; elsewhere never read | same bits (the same values in the same places) | G0; T | The default on every axis value of every split (no axis changes it); 0 is the fallback (EXL3_TC_LEAN_P2_TABLE2_ONE_WARP, or _PLAIN_ONE_WARP with --fitq_decode_down_stash=0: one warp a block, 33 before qs19). The _h entries (research P8, pointer 61: _xph, _xqh, _axph, _axqh) split each H128 block's 128 columns over two warps (two values a lane instead of four), the Hadamard's last stage through shared memory between the two, the same FP64 operations in the same order. Under the 29 Oct owner rule (an identical path not slower is the default, even in noise) it runs where its call time was not slower at both widths: 1 to 4 rows (exl3_tc.c TC_HALF_ACTIVATION_MOST_ROWS). | source/models/deepseek_v41_flash/options/ds41f_options.c, source/models/deepseek_v41_flash/builder/ds41f_program_experts.c, source/engine/library/exl3/exl3_tc.c, source/engine/library/exl3/kernel_exl3_tc.cuh; CMP 170HX (14 Dec 2026, qs19 on h58, 4 cards, call median over 2 cards a width, K2.5/K3, us against 33): gate 16 of 16 cells bit-identical (r1 to r64), ONE_STREAM sweeps 1..64..1 batch-invariant; 1 row -0.28/-1.17, 2 -0.30/-0.63, 4 -0.37/-0.05, 8 +0.26/+0.21, 16 -0.34/+0.46, 24 +0.86/-1.56, 48 +2.89/+0.44, 64 -1.27/-0.56; cf 1 row -0.92/-0.14, 2 -0.75/-0.58, 4 -0.58/-0.30; qs19b on h58b (98b4138b, 4 rounds): gate 16 of 16 bit-identical, sweeps batch-invariant, call 1 row -0.97/-0.71, 2 -0.77/-0.42, 4 -0.25/-0.40, 24 -0.24/+0.38, 48 +0.37/+1.20 (energy lower at 1 to 4 rows but K2.5 4 rows -0.02 mJ). |
| --exl3_tc_group_combine | deepseek_v41_flash | 0..1 | 1 | Run the decode TC MoE combine in lane groups, four (row, H128 block) tasks a block, in calls of 8 rows or more. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 (the stage description's exl3_group_combine) and PP5_A4NX's A4NX layers (the limit word's DS41F_PP_EXL3_TC_WARP_COMBINE), every codebook and every decode combine (_s2, _s2f, _s1, _s1_b, _s2_x, _s1_x); prefill never reads it | same bits (each route's Hadamard, scales and slot-order sum: the same FP64 operations in the same order) | G0; T | The default on every axis value of every split (no axis changes it); 0 is the fallback: a warp a route, one task a block (the _w entries, tc_combine, before c2), at every row; calls under 8 rows keep it at 1 too (exl3_tc.c TC_GROUP_COMBINE_LEAST_ROWS). The lane groups (tc_combine_groups) hold a task's route in 8 lanes of a warp, 16 outputs a lane: the Hadamard's bits 0 to 3 in registers, one swizzled shared transpose, bits 4 to 6 in registers, then the routes summed in slot order in a lane's registers. Under the 29 Oct owner rule (an identical path not slower is the default, even in noise) it runs where its call time was not slower at both widths: from 8 rows (at 1 and 2 rows a row's 40 tasks fill only 10 blocks). | source/models/deepseek_v41_flash/options/ds41f_options.c, source/models/deepseek_v41_flash/builder/ds41f_program_experts.c, source/engine/library/exl3/exl3_tc.c, source/engine/library/exl3/kernel_exl3_tc_moe.cuh; CMP 170HX (14 Dec 2026): cg27 on c2 (eba04f1f against e2580dbf's kernels, the rows7 harness): gate 118 of 118 cells bit-identical (pointers 2, 33, 53 at 1 to 64 rows, 3, 4, 42, 49, 55, 56 at 1, 4, 8, 24, 64; K2.5 and K3), ONE_STREAM sweeps 1..64..1 of 2, 33 and 53 batch-invariant; call at 384 distinct sets, REPS 2, median over 2 cards a width, lane groups less a warp a route, us (33 / 53), K2.5: 1 row +1.57/+1.83, 2 +0.85/+1.46, 4 +0.14/-0.09, 8 -0.18/-0.51, 16 -1.74/-1.73, 24 -2.29/-1.08, 48 -2.87/-4.64, 64 -7.51/-7.83; K3: 1 +1.29/+1.34, 2 +0.69/+1.00, 4 +0.24/+0.08, 8 -0.39/-0.35, 16 +0.59/-0.92, 24 -4.98/-1.02, 48 -1.46/-4.46, 64 -6.63/-9.92 (53's call at 64 rows 909.1 us K2.5, 1089.4 us K3); hence lane groups from 8 rows (TC_GROUP_COMBINE_LEAST_ROWS). The A4NX and FITQ forms card tests check the fallback's rows bit for bit. |
| --a4nx_decode_pointer_steps | deepseek_v41_flash | 0..1 | 1 | Run the ring steps of A4NX's I8X2 decode TC MoE products two a turn at running pointers. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on an A4NX map's layers at --exl3_tc_form=1 (I8X2, tp4_a4nx's default); the other forms and maps never read it | same bits (each item's MMAs in the same order, exact integer sums) | G0; T | The default on every axis (no axis changes it); 0 is the fallback. The products' _i8x2p forms run the steps two a loop turn while every ring refill (stages - 1 steps on) and B load (one on) lies within the item: B and the refills at running pointers, the turn's two stages from its first step (no s < steps predicate, no address from the step index), each tile's ring reads a per-step base and a constant offset; the last steps (at most stages) in the loop of _i8x2; no spill. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tc.cuh; sm_80 SASS (7 Dec 2026): instructions a k step K2/K2.5/K3, one n8 group 161.5/163/164.5 against _i8x2's 174/180/180, two groups 177/180.5/180.5 against 241/205/205; every other kernel's SASS unchanged. CMP 170HX card test (7 Dec 2026): every case's output memcmp-equal to _i8x2's (rows 1-64 of 384 experts and 8 and 64 of 8, intermediates 640 and 512, short and default forms, K2/K2.5/K3, twice; compute-sanitizer memcheck 0 errors); a call's time relative to mul1's in its own pair -10.0/-6.9/-8.5% at K2/K2.5/K3 (each case -3.4 to -16.0%), one row -5.5%. |
| --fitq_prefill_row_sums | deepseek_v41_flash | 0..1 | 1 | Sum each FITQ prefill TC MoE operand row once, in its operand launch, instead of in every GEMM column block. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers; other maps never read it | same bits (the operand launch adds each row in the GEMM's FP32 order) | G0; T; golden release54 R=6 | The default on every axis (no axis changes it); 0 is the fallback. The operand launches (exl3_tcp_operands_rs, exl3_tcp_down_*_rs) write each operand row's centre residual, 1.64453125 times its sum, once a (position, projection), and the GEMMs' _rs forms read it in the epilogue instead of summing the row's FP16 operands at every k16 step in each column block. The workspace holds a word a row for it. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tcp.cuh; CMP 170HX card test (7 Dec 2026): every TCP form's whole output (rows 512, 1,024 and 2,048; intermediate 640 and 512; K2/K2.5/K3; base, hybrid, default and two-block forms) memcmp-equal with and without; a prefill call (operands, GEMMs, activation, down) at intermediate 640 K2/K2.5/K3, 2,048 rows 10712/10739/9685 us against 13001/13094/12313, 1,024 rows 6594/6542/5797 against 7558/7537/6857; at 512, 2,048 rows 9570/9593/8659 against 10498/10428/9544. TP4_FITQ on the LDLQ-encoded map, the 253,477-token prompt at a 393,216-token context: --wide_rows=2048 65.68 s, 3859 tok/s (row sums 0: 70.83 s, 3579 tok/s), --wide_rows=1024 76.27 s, 3323 tok/s (79.84 s, 3175 tok/s), the same text; the 2.7K-token Fraser prompt's TTFT at 64K 1429-1437 ms (1493-1515), at 1M with --wide_rows=1024 1626-1633 ms (1672-1680), the same texts; golden release54 R=6 captures byte-identical to the reference set (324 data files and cases.jsonl). |
| --fitq_prefill_form | deepseek_v41_flash | 0 FP16;1 I8X2 | 0 (tp4_fitq with the lane stream and shared operand rows: 1, I8X2; 0 with DIAG_MOE_STATS) | Choose the operands of FITQ's prefill TC MoE products: FP16 hi/lo planes, or two INT8 planes a value as the decode's I8X2. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers whose decode takes the lane stream (--exl3_tc_form=1, --fitq_decode_k_order=3) and shared operand rows (--fitq_shared_operand_rows 1 or 2 on a layer whose routed gate and up suh all match); other layers and maps never read it | not the same bits as 0 (INT8 operands, a step of peak/127/254 a row; exact s32 sums) | G0; T | TP4_FITQ's default on every axis value; 0 is the fallback, and the default where the command misses a condition of the lane stream or of the shared operand rows: an explicit 1 there refuses to start, and the saved sessions' folder is 0's. 1: the operand launches (exl3_tcp_operands_i8x2, exl3_tcp_down_*_i8x2) write each row's bytes, step and centre residual, and the products (exl3_tcp_gemm_gate_up_*_i8x2, exl3_tcp_gemm_down_*_i8x2: m16n8k32 u8 x s8 MMAs in the decode's lane tiles, gate and up in one launch) take items of 24 rows (gate/up) and 32 (down), two blocks a multiprocessor. --fitq_prefill_row_sums and --exl3_tcp_two_blocks do nothing on such a layer. DIAG_MOE_STATS reads FP16 rows: with it the default is 0 and an explicit 1 is refused. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tcp_lanes.cuh; a bench of the products alone outside the engine (CMP 170HX, 22 Dec 2026, K3, 2,048 rows of six experts, 640 columns): 4,439 us against 8,381 for FP16's with shared operand rows. K3, a cold prompt of 50,026 tokens at a 1M context, 2,048-row chunks, three runs an arm, 0 / 1 / 0 (22 Dec 2026): 13.10 / 11.00 / 13.09 s, 3,819 / 4,548 / 3,821 tok/s. |
| --exl3_prefill_form | deepseek_v41_flash | 0 FP16;1 I8X2 | 0 | Choose the operands of a mul1 map's prefill TC MoE products: FP16 hi/lo planes, or two INT8 planes a value over weight codes rounded to one byte. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a map's mul1 layers whose experts are one width a rank (--exl3_expert_rotation 0, 3 or 4); other layers and maps never read it | not the same bits as 0 (INT8 operands, a step of peak/127/254 a row; a weight's integer rounded from 0..1020 to a byte, 0.8 % of the weights' rms; exact s32 sums) | G0; T | Off on every axis value: other bits (54K tokens' first token 13.20 to 12.09 s; KL 0.05145 to 0.05171 on long54, 0.05011 to 0.05007 on long54even; top-1 92.594 to 92.357 % and 92.733 to 92.850 %; golden 54 equal, its short prompts never run it; SERVING.md). 1: the operand launches (exl3_tcp_operands_i8x2q, exl3_tcp_down_*_i8x2q) write each row's bytes, step and centre residual, and the products (exl3_tcp_gemm_*_i8x2q: m16n8k32 u8 x s8 MMAs over the natural trellis, the FP16 base forms' items, two blocks a multiprocessor) take them; --exl3_tcp_two_blocks does nothing on such a call. An explicit 1 with --exl3_expert_rotation 1 or 2 refuses to start on TP4_EXL3. The value is part of a saved session's identity. DIAG_MOE_STATS reads FP16 rows and refuses 1. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/engine/library/exl3/kernel_exl3_tcp_mul1.cuh; a bench of the products alone outside the engine (CMP 170HX, 23 Dec 2026, K3, 2,048 rows, 640 columns): 5,332 us a call against 7,276 for FP16's. |
| --fitq_shared_operand_rows | deepseek_v41_flash | 0..2 | 2 | Compute FITQ's TC MoE gate/up operands, decode and prefill, once a row on layers whose routed gate and up suh all match (2: each row over 8 blocks in decode calls of at most 16 rows). | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1, --exl3_tc_form=1 (I8X2) and --fitq_decode_k_order 2 or 3 (lane tiles, the lane stream) on a FITQ map's layers; other forms and maps never read it | same bits (each pair's gate and up operand row is the row's: the same bytes, the same products), but 0 also takes --fitq_prefill_form to 0 (prompts in chunks of more than 64 rows in FP16) | G0; T; golden release54 R=6 (pending) | The default on every axis (no axis changes it); 1 is the fallback for the spread rows (one 640-thread block a row) and 0 for the shared rows (per pair on every layer). Prefill calls (over 64 rows) take one operand launch of a block a row for both products at 1 and 2 alike (exl3_tcp_record.shared_gate_up_rows): a position's product reads its row's operand, and the row's step and residual are written to each of its positions. 2 (EXL3_TC_SHARED_ROWS_SPREAD): a call of at most 16 rows writes each shared row with 8 blocks of 160 threads (exl3_tc_operands_*_i8x2l_s_o8), each its own 640 columns' bytes, steps and column sums, the scale group's peak across its blocks by a barrier in module memory (an arrival count that only grows and two peak words by the epoch's parity: no reset launch); keep-pairs calls and calls of more rows keep 1's entries. With 1 the TP load reads back every FITQ layer's routed gate and up suh (w1 and w3 of each expert, from the layer's first card) and compares their bytes with the first; a layer where all match takes the _s entries (exl3_tc_operands_*_i8x2l_s and the gate/up products' _s forms: one operand row a row of the call, at the row's first pair's gate place), every other layer (one whose experts draw their own gate/up sign_in) the per-pair entries. The load's line "TP FITQ shared operand rows" gives the count. FITQ's encoder draws one gate/up sign_in a layer, so its maps share. | source/models/deepseek_v41_flash/options/ds41f_options.c, source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.c, source/engine/library/exl3/kernel_exl3_tc_moe.cuh, source/engine/library/exl3/kernel_exl3_tcp_moe.cuh; exl3_widths_test (the check: a shared layer, one differing expert, w1 against w3); ds41f_exl3_tc_fitq_card_test (IDENTITY shared_suh, 42 calls a width the same bits; IDENTITY shared_rows_residuals and shared_rows_sums, 126 prefill calls the same bits); a card run (7 Dec 2026, K2, the lane stream at two blocks, the card at its power cap, a call's period against 0): 64 rows 928.5 -> 892.9 us (operands 86.6 -> 13.0 us), 141.3 -> 135.8 mJ; 8 rows 181.2 -> 177.1 us (operands 15.5 -> 9.3 us), 27.6 -> 26.9 mJ; 2 against 1 (12 Dec 2026, CMP 170HX, the decode call with lean items, sustained, two runs each in a rotating order, K2/K2.5/K3): 1 row 34.11/36.37/38.46 us against 36.31/38.52/39.64, 2 rows 54.68/60.95/65.65 against 56.47/62.14/66.86, 4 rows 88.11/97.43/104.44 against 89.27/98.48/105.61, 8 rows 147.24/167.34/181.98 against 148.78/167.50/182.69; 12-16 rows -0.2 %, 24-64 rows +0.1 % (hence the bound at 16); the call's output and operand digests equal at 1-64 rows; prefill against 0 (22 Dec 2026, CMP 170HX, K3, intermediate 640): 2,048 rows 8737 us (0: 10680), 1,024 rows 5060 (5966), 512 rows 3887 (4290); TP4_FITQ, K3 map, 1M context, 2,048-row chunks, 50K-token cold prompts, two runs an arm in turn: 3,813 tok/s (0: 3,691), the same text |
| --fitq_layer_input_scales | deepseek_v41_flash | 0..1 | 1 | Store the suh of a FITQ layer whose routed gate and up matrices all hold the same once on each card. | load, generate, serve | TP4_EXL3 THIN/BATCH with --exl3_tc_moe=1 on a FITQ map's layers; other maps, and a layer whose experts draw their own gate/up sign_in, never take it | same bits (the kernels read the same scales at another place) | G0; T | The default on every axis (no axis changes it); 0 is the fallback: every matrix holds its own. The plan reads the gate and up suh of four of a layer's experts from the map; where they match, expert 0's gate matrix holds the layer's suh last and the other 767 are stored without theirs, svh and the row scales right behind the trellis (exl3_storage.h, enum exl3_input_scales): 7.5 MiB a layer a card less. The load compares every matrix's suh with the layer's as it cuts the shards and refuses the start if one differs, naming this knob. The room can admit one more session, whose wide step can have fewer rows: --session_slots gives the count. | source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_layer_scales.c, source/engine/formats/weights/exl3_storage.c, source/engine/library/exl3/kernel_exl3_tc_moe.cuh, source/engine/library/exl3/kernel_exl3_tcp_moe.cuh; tp_weights_test (the shards' bytes, a differing suh refused); on the host's fit, checkpoint 1214's K3 map (40 FITQ layers): 299.6 MiB a card less |
| --tp_queries_piece | deepseek_v41_flash | 0..1 | 1 | Project wide-program queries by piece alongside wq_b. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri05 30K prompt -77 ms; same bits (R&D log, 4 Nov 2026). |
| --tp_index_span | deepseek_v41_flash | 0..1 | 1 | Scan/select a span of chunk index rows per launch. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri05 30K prompt -51 ms; same bits (R&D log, 4 Nov 2026). |
| --tp_core_compact_halves | deepseek_v41_flash | 0..1 | 1 | Write split-half core results into compact wo_a rows. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri06 -9/-11 ms on prompt controls; same bits (R&D log, 4 Nov 2026). |
| --dense_skinny_bf16 | deepseek_v41_flash | 0 retain default;1/4/8 outputs per block (other CLI-range values fail preparation) | 0 (retain measured wide1 output/block) | Tile BF16 skinny dense outputs per block above 48 rows; zero retains wide form. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --dense_skinny_f32 | deepseek_v41_flash | 0 retain default;1/4/8 outputs per block (other CLI-range values fail preparation) | 0 (retain measured skinny4 outputs/block above48 rows) | Tile FP32-weight skinny dense outputs per block above 48 rows. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri05 mode1:30K8.488 ->8.694s (+206ms, slower), Fraser1.459s; identical (R&D log, 4 Nov 2026). |
| --prefill_fast_math | deepseek_v41_flash | 0..63 | 0, TP4_FITQ2 fast takes 61 with a sum card or 49 without | Add 1 for the CMP router, HC mix and TP4 attention projections with a different sum order in wide and full prompt chunks of at least 512 rows. With --tp_sum_card on TP4_FITQ2 add 4 for native shared expert and attention products and 8 for block INT8 transfers on the largest WIDE front. Use 4 alone only for tests. Add 16 for online attention on TP4_FITQ2 wide chunks with the rank core. Add 32 for packed transfers in the upper layers of a merged 4096-row step. Fast omits bit 32 at a smaller width. | load, generate, serve, capture | TP4_FITQ2, PP4_FITQ2, PP5_FITQ2, PP5 | order-changing | G0 | May change answers and kept prefixes. Shorter chunks and decode keep their arithmetic. This build refuses unimplemented bits. | Experimental. See docs/USAGE.md. |
| --prompt_products | deepseek_v41_flash | 0..31 | 25 on TP4_FITQ2, else 0 | For 1024 prompt rows add 1 for the site mix. On pipelines add 2 for wo_a and 4 for wq_b. On TP4_FITQ2 add 8 for the joined wq_a and wkv, 16 for converting inputs once for wq_b without the index and wo_b. | load, generate, serve | TP4_FITQ2, PP5_FITQ2 and PP5 | same bits | G0 | Other shapes and cards keep the ordinary product. | source/models/deepseek_v41_flash/builder/ds41f_program_launches.c |
| --dense_staged | deepseek_v41_flash | 0,8,16,32,64 | 64 (16 up to v0.0.17) | Stage wide dense-product inputs once for a block of up to this many outputs. | load, generate, serve | TP4_EXL3 THIN/BATCH; the CMP cards of PP5, PP5_A4NX and PP5_FITQ2 | same bits | G0; T | Admits 0/8/16/32/64. A product takes the widest form up to this whose blocks its outputs fill (a router's 384 and the index compressor's 512 outputs 64, the index weights' 32 outputs 32). On PP5 the bfloat16 products of a prompt chunk on the CMP cards (the router gates, the index compressor); not with --official_reference=1. | source/models/deepseek_v41_flash/options/ds41f_options.c; rk05 2K prompt1.175 ->1.150 s; Fraser1.393 ->1.385 s, 30K equal; same bits (R&D log, 4 Nov 2026); PP5: R5, 6 sessions of 1M, a cold 53,866-token prompt to its first token 12.40 / 12.41 s -> 12.20 / 12.19 s alone (--span_core=0), 11.54 / 11.58 s -> 11.44 / 11.45 s with --span_core=1; same bits: golden 54, long54, long54even and 16 lengths to 53,865 tokens (21 Dec 2026). |
| --original_dense_staged | deepseek_v41_flash | parser0..16; admitted0 or16 | 0 | Stage original TP4 BF16/FP32 dense products. | load, generate, serve | original TP4_PRO CMP wide dense products | same bits | G0; T | Parser accepts0..16, but nonzero preparation admits only16 and placement=tp4_pro. There is no additional exact-only numerics gate; eligible BF16 input, BF16/F32 output, size/row-scale and >=64-row dense restrictions remain. Ineligible shapes retain or refuse through the named preparation path (S main.c:1224; dense_linear.c). | source/models/deepseek_v41_flash/options/ds41f_options.c; Merged default0. Inherited XO04 eight dense shapes are byte-identical. XO05 selected/digest/canonical-state continuity passes Fraser/2K/30K; strict nine-request cold controls all cached0 give staged967 versus TP965 tok/s. Older962/965 values were cold-HOLD. No material whole-model gain, fresh S speed result or automatic prefill/ttft axis promotion (original_axis_handoff_v2.md:77,101; R&D log of 5 Nov 2026). |
| --original_head_offload | deepseek_v41_flash | 0..2 | 0 | Target-only exact BF16 vocabulary cuts on four CMPs, F32 gather and unchanged native PRO sampler. | generate, serve | Original native PP5 8/7/7/7/11 (the L4 layout) on four CMP170HX and RTX PRO6000 Blackwell | Mode2 scoped bitwise equality to native-PRO balanced; strict original exact unqualified | Mode2 is a qualified raw alternative, not selected by an axis after TP4_PRO at pipeline depth 2 with 1 serving slot wins the C1 decode comparison; rebased binary merge gate pending | 0 retains the native PRO head. With 1 or 2 the serve's session fit counts the offloaded head's arenas (its CMP shards and, with 2, a flight bank per pipeline step), so max and an explicit count are what opens. 1 uses shared planes and a PRO visit lease. 2 uses immutable flight banks and owner-scoped PRO ordering, including headless prompts; pipeline depth bounds bank storage. Refuses TP/EXL3, emulated PRO, official recipes and other placement. Each CMP adds330956800 HEAD bytes plus bounded planes/control; FULL/WIDE retain their prefix. Since v0.0.9-beta PP5's base layout is R5: with 1 or 2 the run takes the L4 layout in place of an axis layout (startup's `layout: ... for --original_head_offload` line), and a `--layout` the user gives that is not L4 is refused. | Banked mode2 has conditional full-vector/state and paired native C1 evidence across all three text genres; C2 and higher concurrency regress and are excluded. Prefill is unmeasured. Mode1 is retained without a new run and has no automatic selection. Defaults remain0; explicit0 restores the PRO head. The current head path includes shared immutable programs/graphs; its native output/resource scope is recorded separately. The rebased binary requires default/canonical and C1 integration confirmation. source/models/deepseek_v41_flash/head_offload/ds41f_head.c, source/models/deepseek_v41_flash/head_offload/ds41f_head_banks.c and source/engine/runtime/step/step_flight_programs.c. |
| --original_wide_experts | deepseek_v41_flash | 0..1 | 1 for compatible TP4_PRO recipes; 0 elsewhere | Run original TP4 expert jobs over complete chunks with lossless slab gathers. | load, generate, serve | original exact TP4_PRO CMP wide experts; native PRO retained | same bits in recorded current-recipe fixtures; joins unqualified | G0; T | Nonzero requires TP4_PRO exact, native PRO, precision/reference linear and CMP-reference, FP32 wire, wide64..1024, code_wire0, attention_owner0, no BATCH, exl3_wide_entry0 and split/full-split0. Model additionally requires quad exact-output shards, no EXL3 TC-MoE and compatible state/row geometry. Separate core/overlap combinations need their own gates (S main.c:1236; model_v41_tp2_model.c:98). | source/models/deepseek_v41_flash/options/ds41f_options.c; Measured O source75 raw/alias both-parent gate now passes: cold-prefill median967->1363tok/s(+40.95%); Fraser C1/C4/C8 medianTTFT4417.75/17609.85/35087.25->3197.60/12706.85/25290.30ms(-27.62/-27.84/-27.92%); aggregate end-to-end throughput improves9.63/9.72/9.69%, while C8per-stream rate falls0.48%. All46fullFraser responses plus9fixedAPI outputs/counts/finishes agree; fixed-input GEN00/10 preserve selected records,904960activeF32 logits and canonical state. Cold nonce calls have small prompt-count differences, not identical input IDs. NativeV1windows remain exit1; independent repair-aware whole-proof equality/alias lineage passes, first50sCPUreader attempt failed then unchanged120sallowance passed. Not currentS10/official/overlap+wide/mixed/1M proof. Existing raw default0/no S axis; conditional original/balanced/single-or-multiple/prefill-or-ttft mapping awaits final-main/default-resolution gates (O REPORT_v3.md; evidence/o3_tp_wide_both_parent_root02.json SHA0da4dae92d6e9a72ad6b1cadc26f5d34a2eec4ea2ea6b337bdc70dcff2a6df38). Historical GEN06 pilot remains in R&D log of 5 Nov 2026. Integration batch selects this default only within existing admission, with chunk_core0; explicit0 retains the slab path. |
| --tp_parallel_launch | engine | 0..2 | 2 on TP4_FITQ, TP4_FITQ2 and TP4_EXL3; else 0 | Launch each TP card's graph groups from a separate host thread; 2: a front (prefill) step's groups only, other graph steps in turn. | load, generate, serve | all TP placements; PP ignores this tensor control | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. Startup starts the per-card launchers by itself whenever TP segments run eager (--step_graphs=0, or a card whose step graphs are full: "step graphs: full on card"), whatever this knob says (v0.0.10-beta); there 0 and 1 launch alike, and 2 launches every group with an eager member from the launchers. | source/engine/cli/cli_options.c and cli_engine_start.c. Measured through this knob on the release branch's pre-fix executable, whose startup did not start the launchers by itself (7 Dec 2026): TP4_A4NX's 2.2 bpw map at 65,536 tokens with --session_slots=max (42 thin sessions, card 0's step graphs full, its later segments eager), Fraser T=0: at 1 it served 8 single-session requests and two batches of 8 sent 3 s apart without the exchange's deadline trap that stopped 0 at its first request, and the 8 single-session texts equal the same executable's with every step graph kept (40 sessions, --card_memory_kept_free_mib=1024), 8 of 8. TP4_FITQ's default 2 (13 Dec 2026, v3 map, the same binary, ABBA, every pair's probe50k and one-stream texts equal): 1 took a 50K first token in 15.08 / 15.08 s against 15.23 / 15.25 at 256K and 2,048 rows, and 13.50 / 13.45 s against 13.54 / 13.53 at 1M focus=prefill, for one-stream decode 0.25 to 0.4 % slower; t5n's decode trace put that on the decode steps' launches (four threads' graph launches 1.65 ms a call against 0.18 ms in turn, the traced step 17.00 ms against 16.25), which 2 leaves in turn. TP4_EXL3's default 2 (23 Dec 2026, 2.9 bpw K3 map of 1214, 0 then 2, texts equal): a 53,865-token prompt at 1M 13.37 then 13.30 s, a 16,000-token prompt beside a decoder (8 sessions of 524,288, BATCH) 6.993 then 6.925 s, that decoder 21.30 tok/s with both, 8 users the same within their spread. |
| --tp_pipeline_timer_slack | engine | 0..1 | 1 | Let the TP group coordinator (THIN at --pipeline_steps 2 or more) and --tp_pipeline_overlap's workers sleep with the card workers' 1 us timer slack; 0 keeps the process's 50 us. | load, generate, serve | TP placements at --pipeline_steps 2 or more (TP4_FITQ's single and balanced rows; --tp_pipeline_overlap's TP4_PRO workers, unmeasured there); inert in BATCH, at depth 1 and on PP (its card workers always had 1 us) | same bits (the same launches; only when a poll's sleep ends) | G0; T | The default on every axis; 0 is the fallback. Axis mapping: focus; every focus value on every split gives the default 1 (decode and the first token both measured no worse), so no axis set inserts it. A coordinator polling a card's wait with the process's slack can see a step's end up to 50 us late. | source/engine/runtime/step/step_pipeline.c (group_worker, overlap_worker), step.h's group slack. 7 Dec 2026, TP4_FITQ on the LDLQ-encoded map, --concurrency=single (THIN, --pipeline_steps=2, --wide_rows=2048) at 65,536 tokens, C1 over 3 fixed Fraser T=0 nonces, ABBA (0, 1, 1, 0) in one run: 268.60 -> 268.98 tok/s (17.575 -> 17.554 ms/step, 4.72 tokens/step both), the first token 1405.9 -> 1402.5 ms; each nonce as fast or faster with 1 (275.7/276.1 -> 276.2/276.2, 267.1/267.5 -> 267.7/267.8, 262.4/262.8 -> 263.0/263.0 tok/s); texts identical. |
| --tp_graph_parts | deepseek_v41_flash | 1..8 | 1 | Partition each card's graph behind the prefill cone. | load, generate, serve | all TP placements; PP ignores this tensor control | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri05 parts8:30K8.488 ->8.871s (+383ms, slower), identical (R&D log, 4 Nov 2026). |
| --tp_ordered_wide | deepseek_v41_flash | 0..1 | 0 | Use ordered-wide attention trunk products for EXL3 prefill. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_graph_branches | deepseek_v41_flash | 0..2 | 1 | Branch shared-expert work beside routed experts; mode two includes BATCH. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; engab18 C1 round -0.34 ms; same bits (R&D log, 3 Nov 2026). |
| --tp_piece_rings | deepseek_v41_flash | 0..1 | 0 | Exchange BF16 wide results over 64-row pieces instead of eight-row slabs. | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order; same bits scoped to column-owner recipe | G0; T | Changes ring ownership/order when tp_ring_column_owners=0; retain column_owners=1 for the same-bits recipe. BF16 TP exchange only; no isolated performance claim. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_trunk_shape_slices | deepseek_v41_flash | 0..1 | 1 | Use the measured slice count per THIN trunk shard shape; zero forces four. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; trunk01 ordered chains maxdiff0 at1..16 slices; engab02 same tokens,255token2.032 ->1.975s (+2.9% rate). Six-row wkv25.6 ->15.4us (GAP_ANALYSIS.md). |
| --tp_bf16_slab_rings | deepseek_v41_flash | 0..1 | 0 | Use BF16 slab-ring attention sums instead of whole-row FP32 accumulation. | load, generate, serve | TP4_EXL3 THIN/BATCH | lossy (BF16 intermediate sums); sum order | G0; T | BF16 rings only; inert with FP32 wire. BATCH/thin-tail forms already retain slab-ring completion. For wider attention, enabling this changes intermediate rounding versus FP32 whole-row accumulation (ds41f_program_gathers.c). | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_wide_exchange | deepseek_v41_flash | 0 legacy;1 push;2 owner sums;3 owner rings;4 CE owner sums;5 CE rings | 5 | Choose wide transport: push, slab rings, owner sums or copy-engine rings. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits on TP4_EXL3 (pf19, pf07); TP4_FITQ: 4 gives other prefill bits than 5 | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; pf19 CE owner sums/overlap (TP4_EXL3): 30K prefill19.08 ->14.80 s; joint recipe (GAP_ANALYSIS.md). TP4_FITQ probe50k T=0 at 1,024 rows (12 Dec 2026): 5 aecdb0ff, 4 e2e3efe9. |
| --tp_split_overlap | deepseek_v41_flash | 0 off;1 overlap;2 serial;3 attention;4 FFN;5 pipeline;6 joint;7 joint down | 7 (tp4_fitq2: 5) | Overlap layer halves and wide exchange with a chosen split schedule. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits on TP4_EXL3 (ri01); TP4_FITQ: the halves give other prefill bits than 0 | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri01 same bits (TP4_EXL3); earlier mode6 rb02 12.370 ->12.057 s (R&D log, 4 Nov 2026). TP4_FITQ probe50k T=0 at 1,024 rows (12-13 Dec 2026): 7 aecdb0ff, 0 f1b864a4; 512 rows: 7 88f98fb5, unsplit e2e3efe9. |
| --tp_split_least_rows | deepseek_v41_flash | 0..2048 | 0; the multiple set of the TP4 splits 512, on TP4_FITQ2 448 | Run chunks below this row count whole instead of split. On TP4_FITQ2 448 runs a prompt's step of 448 rows as 256 + 192, the sums of one piece under the work of the other (overlap 5, CE rings, grouped tail products, local pool products and router. Shared keys need --tp_chunk_core=1, ordinary math and no sum card. Without shared keys, ordinary and fast masks 17 and 49, also 29 and 61 with --tp_sum_card. This unpadded FULL step always sums on the four ranks); 512 or 0 keeps it whole. First token of a cold prompt at 1M, 2.60 bpw map, four CMP cards at 150 W: 500 tokens 348 -> 258 ms (1,437 -> 1,937 tok/s), 1,000 521 -> 430 (1,919 -> 2,327), 2,000 717 -> 625 (2,788 -> 3,201); 40 and 2,700 the same. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits on TP4_EXL3 as --tp_split_overlap; TP4_FITQ: a chunk run whole gets other prefill bits; TP4_FITQ2: the step of 448 rows has the same bits in one piece and in two (32 prompts of 16 lengths, 24 positions each) | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect on TP4_EXL3. TP4_FITQ probe50k T=0 (13 Dec 2026): 1025 at 1,024-row chunks f1b864a4 (19.68 s) against 0's aecdb0ff (14.87 s). |
| --tp_launch_trims | deepseek_v41_flash | 0..1 | 1 | Remove redundant ring-input copies and wo_b quantization launches. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rd04-series BATCH12 launches/card2112 ->1906 across retained trim package; reference identity qualified before windows; no isolated percentage inferred (R&D log, 2 Nov 2026). |
| --tp_full_split_overlap | deepseek_v41_flash | 0 inherit;1..7 as tp_split_overlap | 0 | Override full-program split overlap; zero inherits tp_split_overlap. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits where --tp_split_overlap's are (TP4_EXL3) | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_chunk_kernels | deepseek_v41_flash | 0..31 | 31 on TP4_FITQ2, 0 the general launches | Add the bits to select chunk kernels. 1 uses the rank attention core for pooled wide halves from 512 rows. 2 selects expert slices at 512 rows and narrow downs at 1024. 4 selects paired query and key products, packed conversions, the staged router and atomic expert masks. 8 groups the rotations and layer 20 state writes of wide chunks from 512 rows on CMP cards. 16 uses four aligned FP32 stores as one vector for held down projections. | load, generate, serve | TP4_FITQ2 | same bits | G0 | The rank form needs --core_row_blocks and --core_softmax_once enabled. Bit 16 needs bit 2 and short tiles on class 80, 512 or 640 intermediate columns, 192, 256, 768, 1024 or 2048 prompt rows and a complete prompt code set. Use 15 to disable vector stores. Other shapes keep the general launches. | MEASURED 1 Jan 2027, four CMP at 150 W, 2.60 map, 2048 rows. At 60000 tokens the original 1024 and 2048 dispatch saved 95.53 ms over four pairs. Adding the three shorter heights saved 15.50 ms at 500 and 27.12 ms at 2000 over 22 pairs each. Same sampled logits. |
| --tp_chunk_core | deepseek_v41_flash | 0..1 | 1 | Run a chunk's attention core over the whole chunk. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; pf16 30K prefill18.93 ->17.80 s; same bits (GAP_ANALYSIS.md). |
| --original_chunk_core | deepseek_v41_flash | 0..1 | 0 | Use original TP4 full-head attention core on whole eight-row slabs. | load, generate, serve | original exact TP4_PRO CMP full-head chunk core; native PRO retained | same bits in recorded current-recipe fixtures; joins unqualified | G0; T | Nonzero requires TP4_PRO exact/native PRO/precision/reference/CMP-reference/FP32, wide64..1024 divisible by8, code_wire0, attention_owner0, no BATCH/original_batch/wide experts and split/full-split0. Effective only on eligible CMP original full-head chunks with multiple slabs, one piece, no vision, state16 and the retained prefix topology; other core schedules remain separate (S main.c:1272; model_v41_program.c:6056). | source/models/deepseek_v41_flash/options/ds41f_options.c; Merged default0. Inherited source8a434dc/GEN03 completes3 Fraser/2K/30K knob0/1 pairs and3 XO05 continuity controls with power restoration. Selected records, prompt IDs, digests, canonical SAVE and active last-target full-vocabulary F32 bits agree. Single-arm CLI prompt+first diagnostics improve about2%, not HTTP TTFT, fresh S serving or a core/query/wide join. No active S axis selects nonzero; no official-reference claim (R&D log, 5 Nov 2026 02:32,02:42). |
| --original_batch | deepseek_v41_flash | 0..1 | 0 | Admit the fixed original TP4 BATCH48/eight-verifier/eight-slot pilot. | serve | original exact TP4_PRO BATCH48, eight slots/verifiers, pipeline1 | same bits in recorded current-recipe scope; all-step scope unqualified | G0; T; B | Serve-only. Nonzero requires TP4_PRO exact/native PRO/precision/reference/CMP-reference/FP32, exactly one batch_rows48/verifiers8 entry, session_slots8, pipeline1, wide64..1024, DSpark/hybrid block5/positions5. Requires context_slabs1, core_once0, draft_wide0. Refuses code/owner/head/draft shards, draft layers, head streaming/MMA, trunk/router MMA, wide_head, draft_rows, BF16 draft variants, original wide/staged, EXL3 entry, split/full-split and pipeline overlap. Defaults are not rewritten to satisfy this pilot (S main.c:1246; model_v41_tp2_model.c:95). | source/models/deepseek_v41_flash/options/ds41f_options.c; Merged default0. Inherited XO08 target/GEN preservation and XO09 source434a895/rndo_05 serving pass. Six eligible architecture windows each have12 cells and141 request/text/native-count comparisons; BATCH code C1/C2/C4/C8=76.97/119.64/214.25/347.99 tok/s. BATCH C8 beats TP overlap304.48 but loses to PP5 at pipeline depth 8 with 8 serving slots at 539.36. Eight concurrent requests are not an all-eight-owner STEP logits/state or mixed-rollback proof. PP5 depth1 remains a preserved rejection; campaign complete=false with independently valid subsets. No active S axis selects the pilot; original balanced-exactness multiple/decode remains the inherited candidate scope (R&D log, 5 Nov 2026 01:25,01:42). |
| --tp_replicated_embedding | deepseek_v41_flash | 0..1 | 1 | Embed input rows on every rank instead of handing off rank zero. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Needs --tp_draft_layers=0 at 0: the draft's layers on every card (--focus=decode and --concurrency=multiple set them) embed their rows there. Ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_images | deepseek_v41_flash | 0 / 1 | 0 | Take images on a TP4 split of a map: one rank holds the image encoder and every rank its own window of each session's image rows, which its steps read in place of the image tokens' embeddings. | load, generate, serve | TP4_FITQ, TP4_FITQ2 (not run on cards with images), TP4_EXL3 and TP4_A4NX with --tp_wire_bf16=1 and --tp_replicated_embedding=1, without --batch_rows or --decode_lane; refused, named, elsewhere (PP5 takes images without it) | same bits for text requests | G0 | The encoder takes about 1.2 GiB of the card with the most room and a session 50 MiB of every card (40 at --wide_rows=1024), and its fit keeps room for the thin step graphs beyond the cards' 256 MiB reserve, so fewer sessions may fit: the start prints how many fit with it and without it, the encoder's card and what stays free there, and refuses, never shrinking the context, where the count does not fit. Image steps run without step graphs. | source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_vision.c; source/engine/runtime/step/step_images.c. 21 Dec 2026 on K3 at 1M: the golden 54 equal bit for bit at 0 and 1 (325 files); a 50K first token 13.83 to 13.97 s against 13.85 to 13.92, decode structured 362.6 against 365.9 tok/s; 17 of 17 numbered images, 16 in one request 5.675 s (PP5 5.434); a large image 2.92 s. |
| --image_wide_blocks | deepseek_v41_flash | 0 / 1 | 1 | Run the image encoder's matrix products and its attention in blocks of 128 rows instead of 16, so that a value read from the card's memory serves eight times the rows. | load, generate, serve | Splits with an image encoder (PP5; a TP4 split of a map with --tp_images=1) | same bits | G0 | 0 runs the kernels of v0.0.16-beta and older. The wide kernels take the official widths (inputs a multiple of 64, outputs of 128, heads of 64 channels); any other product runs the narrow ones. | source/models/deepseek_v41_flash/vision/ds41f_vision_wide.cu. Lease e6b, 22 Dec 2026, 0 against 1 at 546, 1,120 and 1,344 pixels a side: encoder on a CMP 242.9, 1,712.9, 2,755.9 ms against 24.7, 139.4, 218.2 ms; on the PRO 80.0, 503.1, 795.0 ms against 8.7, 49.7, 81.2 ms; first token on PP5 0.419, 2.191, 3.322 s against 0.201, 0.632, 0.806 s; on TP4_FITQ (K3) with 1 0.222, 0.758, 0.981 s. Same encoder output on both cards; on a CMP PyTorch's too. |
| --tp_compact_scratch | deepseek_v41_flash | 0..1 | 0 (tp4_fitq, tp4_fitq2: 1) | Share a TP card's chunk scratch between launches that never need it at once: the prefill and tail expert workspaces over the attention core's arrays, the chunk's exchange regions one slot of BF16 inboxes. | load, generate, serve | TP4_PRO, TP2, TP4_EXL3, TP4_FITQ, TP4_FITQ2, TP4_A4NX | same bits | G0; T | 0 gives each launch's scratch its own bytes. The workspaces move only where they fit the core's arrays; BF16 inboxes need --tp_wire_bf16=1. Run on cards: TP4_FITQ and TP4_FITQ2 at --tp_wide_exchange=5 (its default), and TP4_PRO at 32K of context (20 Dec 2026, golden 54: every logit of its 54 cases equal with 0 and 1); TP4_EXL3, TP4_A4NX, the TP2 splits and the other exchanges by host tests alone. The default is 0 but on TP4_FITQ and TP4_FITQ2. | source/models/deepseek_v41_flash/options/ds41f_options.c; a1 (19 Dec 2026, TP4_FITQ K3 map of 1214, 1M, one session): 1,024 rows fit where 512 did, 50K prefill 14.95 s against 17.24-17.34; probe50k and four T=0 texts equal at 1,024 rows with 0 and 1 |
| --tp_exchange_priority | deepseek_v41_flash | 0 / 1 | 0 (tp4_exl3, tp4_fitq, tp4_fitq2: 1) | Hand out the blocks of a chunk's exchange kernels before those of the other launches that are ready beside them in a step graph: without it the sum of one half of a chunk waits until the other half's attention core has handed out its last block. | load, generate, serve | the TP splits with --tp_wide_exchange above 0 and --step_graphs=1; no effect on launches outside a graph and on thin steps | same bits | G0 | A graph that holds such a kernel is made with the driver's node priorities; every other graph stays as it was. It moves work only where --tp_split_overlap runs a sum beside the other half of a chunk. Run on cards: TP4_EXL3, TP4_FITQ and TP4_FITQ2; TP4_PRO and TP4_A4NX by host tests alone, so their default is 0. | source/models/deepseek_v41_flash/builder/ds41f_program_gathers.c, source/engine/backend/cuda/backend_cuda_launch.c; ds41f_split_overlap_program_test (the same launches, the exchanges alone ahead). 22 Dec 2026, TP4_FITQ, K3 map of 1214, 1M, a cold 50,026-token prompt, 0 then 1: one session (2,048 rows) 10.72 then 10.28 s, with --fitq_prefill_form=0 12.77 then 12.40 s; two sessions (--concurrency=multiple, 1,024 rows) 12.13 then 11.80 s; the hybrid map 10.74 then 10.34 s, 12.72 then 12.27 s, 12.10 then 11.79 s; every text equal, and every logit of 54 long cases equal v0.0.17's. 23 Dec 2026, TP4_EXL3, 2.9 bpw K3 map of 1214, 0 then 1: one session at 1M, a cold 53,865-token prompt 13.29 then 12.80 s; 8 sessions of 524,288 on BATCH, a 16,000-token prompt beside a decoder 7.014 then 6.904 s, the decoder beside it 21.34 then 21.26 tok/s (its cost), cold prompts of 1,000 and 2,261 tokens and 8 users the same within their spread |
| --tp_index_share | deepseek_v41_flash | 0..4 | 0 (tp4_fitq, tp4_fitq2: 1) | Share a thin step's full index scans over the four ranks, two rows a rank, and gather the selections; 2 a BATCH step's too, 8 rows at a time; 3 only eight-row BATCH programs with at least four verifiers. Mode 4 shares at every BATCH width with at least four verifiers. | load, generate, serve | TP4_PRO, TP4_EXL3, TP4_FITQ, TP4_FITQ2, TP4_A4NX, THIN and BATCH | same bits | G0; T | 0 scans every row on every rank. Only the layers that score every entry (2, 8, 14 and 20) share, where a layer may hold 131,072 entries or more, in thin steps, with 2 in all BATCH programs and with 3 or 4 in the selected programs above. The candidate readers and prefill chunks do not, and no step does with fewer than 8 rows prepared. Modes 2 through 4 use the same banks and two rows per rank. Selection depends on the prepared program, never on a live session count. Run on cards, 1: TP4_FITQ and TP4_FITQ2; TP4_PRO, TP4_EXL3 and TP4_A4NX by host tests alone, so their default is 0. | source/models/deepseek_v41_flash/options/ds41f_options.c; g1 (20 Dec 2026, TP4_FITQ K3 map of 1214, 1M, one stream at T=0, 0 -> 1): 121K tokens of context 173.6 -> 176.2 tok/s, 265K 217.7 -> 223.2, 503K 198.7 -> 207.3, 984K 171.6 -> 184.7; the four answers equal, prefill unchanged; g2 (the same map at 1M, 0 -> 1, A B B A, harmonic mean of four answers): 2,307 tokens 239.4 / 239.5 -> 239.0 / 238.9 tok/s, 66,460 218.5 / 218.9 -> 221.0 / 221.1, 86,012 245.4 / 245.7 -> 248.6 / 248.9; MIA one stream structured 404.8 / 397.9 -> 405.8 / 404.9, code 346.0 / 345.9 -> 345.8 / 346.1, prose 211.3 / 211.6 -> 211.8 / 211.7; every text equal |
| --prefill_row_owners | deepseek_v41_flash | 0..1 | 0 | 1 reads a long prompt in chunks of 8192 rows, and its rest in chunks of 4096 and 3840. Each card computes the attention of its own rows with a copy of the other cards' weights, and the experts stay spread over the four cards. Sessions that write get their steps between the five stages of a chunk that has begun. | load, generate, serve | TP4_FITQ2 | same bits | G0, T | A serve of the 2.60 map with four 1M sessions, --wide_rows=2048 and step graphs. It places the token embedding in host memory and shares the index keys, so --prefill_pairs and the guarded 1536-row step stay off. Starts as usual where a card lacks the room. Refuses the 3.25 map and other splits. Images, a prompt's end and what is left of a prompt while another session writes take the ordinary chunks. | MEASURED 1 Jan 2027, four CMP at 150 W, 2.60 map. First token in ms [tok/s], 0 to 1. 8192 from 1788.0 [4582] to 1675.5 [4889], 16384 from 2953.8 [5547] to 2433.7 [6732], 60000 from 9022.6 [6650] to 6503.7 [9226]. Same texts and logits. |
| --prefill_row_waits | deepseek_v41_flash | 0..2 | 2 | When a card's expert results leave for the rows' owners. 0 waits for every card. 1 waits for the card's own results alone, the last ones in a range of their own. 2 sends the third quarter in two pieces, so that the next chunk half's attention can start between them. | load, generate, serve | TP4_FITQ2 | same bits | G0 | Only with --prefill_row_owners=1. Every sender still finishes before the sum. | MEASURED 1 Jan 2027, in the numbers of --prefill_row_owners. |
| --prefill_row_heads | deepseek_v41_flash | 0..1 | 1 | 1 computes two groups of sixteen heads in one launch, which reads the selected keys and values once. | load, generate, serve | TP4_FITQ2 | same bits | G0 | Only with --prefill_row_owners=1, in the layers with a selection. The four output projections and their order of addition stay. | MEASURED 1 Jan 2027, in the numbers of --prefill_row_owners. |
| --tp_embedding_in_host | deepseek_v41_flash | 0..2 | 2 | Keep one copy of the token embedding in page-locked host memory, which every card reads over the bus, in place of a copy a card: 1 always, 2 only for a serve whose given --session_slots=N fits in no form without it; --session_slots=max, the default, counts the sessions without it. | load, generate, serve | TP4_EXL3, TP4_FITQ, TP4_FITQ2, TP4_A4NX with --tp_replicated_embedding=1 | same bits | G0; T | 0: every card holds the table. Frees 1,262.5 MiB a card and takes as much host memory once; a card reads 10 KiB a row and step. 1 is refused elsewhere, 2 does nothing there. No card figure yet. | source/models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.c |
| --tp_index_key_shares | deepseek_v41_flash | 0..2 | 2 | Let every card hold a quarter of the index keys of layers 2, 8 and 14 and exchange scores or picks above 512 causal entries (up to 512 the selection is local): 1 always, 2 only for a serve whose given --session_slots=N fits in no form without it; --session_slots=max, the default, counts the sessions without it. | load, generate, serve | TP4_EXL3, TP4_FITQ, TP4_FITQ2 or TP4_A4NX with the BF16 wire, at least 8 rows of program capacity, no lane and --official_reference=0 | same bits | G0; T | 0: every card holds every key. Frees 288 MiB a card for a session of 1M tokens (76 with --index_keys_fp4=1) and takes 8 MiB a card at 1,024 prepared rows; 2 moves the token embedding first (--tp_embedding_in_host). 1 is refused elsewhere, 2 does nothing there. No card figure yet. | source/models/deepseek_v41_flash/indexer/ds41f_index_share_records.h |
| --tp_engram_split | deepseek_v41_flash | 0..1 | 1 on TP4_FITQ2, else 0 | Split the two n-gram layers' key projection by stream over the four cards: each computes its own stream's key and the value and exchanges the gates. | load, generate, serve, capture | TP4_EXL3, TP4_FITQ, TP4_FITQ2, TP4_A4NX with the BF16 wire | same bits | G0; T | 0: every card holds and computes the whole projection. 1 frees 180 MiB of weights a card and 40 KiB of scratch a prepared row (210 MiB a card with 1,024 rows, 240 with 2,048). Refused elsewhere. No card figure yet. | source/models/deepseek_v41_flash/options/ds41f_options.c |
| --batch_rows | engine | 1..64; comma list, at most10 | none (THIN); in the concurrency=multiple set of the TP4 splits of a map 8,8,12,12,16,24,32,48, on TP4_FITQ2 8,8,8,12,16,24,32,48 | Prepare BATCH programs at these row capacities instead of THIN programs; a serve keeps up to 32 sessions open on them (TP4_A4NX 8), 8 in a step by default, up to 16 on TP4_FITQ2 with explicit --batch_verifiers. | generate, serve | BATCH of the TP4 splits of a map (TP4_EXL3, TP4_A4NX, TP4_FITQ, TP4_FITQ2) or the separately constrained original_batch pilot | same bits | G0; T; B | Requires pipeline_steps=1 and a TP4 split of a map or the separately constrained original_batch1 TP4_PRO pilot. Multiple EXL3 programs with device draft require batch_draft_rows=1; repeated row counts require explicit distinct verifier counts. Overall prepared capacity max(rows,wide_rows,batch_rows,draft_block) must be at least64; EXL3 BATCH programs may use1..64 rows. Original BATCH requires exactly48 rows/eight verifiers and all original_batch row gates; it is not arbitrary original BATCH admission. | source/engine/cli/cli_options.c; TP4_FITQ2's own menu has a program of 8 rows for four drafting sessions (each session's own token and first draft) in place of the one of 12 rows for two: USAGE.md's table (28 Dec 2026). The way back there: --batch_rows=8,8,12,12,16,24,32,48 --batch_verifiers=1,2,2,4,4,4,8,8. |
| --batch_draft_rows | deepseek_v41_flash | 0..1 | 0 | Batch verifier draft rows into the BATCH program. | generate, serve | TP4_EXL3 BATCH | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; B; D | Nonzero requires batch_rows; with draft_shards it requires batch_wide_head (without draft_layers the result card shares the batched draft's final rows and every rank verifies and cuts them itself). | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. With draft_shards and no draft_layers: --tp_draft_shards's evidence (7 Dec 2026). Axis mapping: every TP4 BATCH row (the concurrency=multiple sets) gives 1. |
| --batch_wide_head | deepseek_v41_flash | 0..1 | 0 | Use the wide target head for BATCH verification. | generate, serve | TP4_EXL3 BATCH | sum order; same bits with batch_thin_bits=1 in the retained recipe | G0; T; B | With tp_head_mma=1 and batch_thin_bits=0, wide and per-slab heads use different split geometry. Nonzero requires BATCH; no isolated speed or quality claim (ds41f_program_head.c). | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --batch_context_slabs | deepseek_v41_flash | 0..1 | 0 | Process BATCH draft context in THIN-sized eight-row slabs. | generate, serve | EXL3 BATCH or the separately constrained original_batch pilot | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; T; B; D | Nonzero requires batch_rows. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --batch_thin_bits | deepseek_v41_flash | 0..1 | 1 | Use THIN numerical splits in BATCH trunk/head/TC-MoE products. | generate, serve | TP4_EXL3 BATCH | sum order | G0; T; B | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --batch_tc_paired | deepseek_v41_flash | 0..64 | 0 | Pair TC MoE short forms from this many BATCH rows; zero disables pairing. | generate, serve | TP4_EXL3 BATCH | same bits | G0; T; B | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj01_card all compared forms identical; paired48 I640 +8.2us/call,I512 +18.4us; all tested sizes slower, kept off (R&D log, 4 Nov 2026). |
| --batch_draft_slots_head | deepseek_v41_flash | 0..1 | 0 | Run one verifier's draft head across eight slots at each position. | generate, serve | TP4_EXL3 BATCH | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; B; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --batch_row_sets | deepseek_v41_flash | 0,8,16,24 | 0 | Use trunk-product row sets above the grouped-row threshold. | generate, serve | TP4_EXL3 BATCH | same bits | G0; T; B | Must be a multiple of8; used above batch_grouped_rows. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj02s same bits; six-shape48-row total r16/r24/r8 284.7/298.0/330.8us versus192.5us _64+reduce; all slower, kept off (R&D log, 4 Nov 2026). |
| --batch_core_once | deepseek_v41_flash | 0..3 | EXL3 CLI3 (active only for eligible BATCH); other placements2; explicit values win | Compute BATCH attention core once; mode2 adds window writes and mode3 pools/deferred slots. | generate, serve | TP4_EXL3 BATCH | same bits | G0; T; B | Accepts0..3. main 39980 omitted EXL3 CLI default3 is active on eligible BATCH; other placements retain2, API description0 is separate. Explicit S code/balanced/multiple/decode selects3; other recorded S BATCH recipes retain2. S10/e4c188e fixed/core3 versus RATE2/core2 full matrix and selected8/256 pass: C8code469.537/432.990, prose382.997/450.231, structured787.722/787.726tok/s. Multiple knobs differ, so these are recipe observations, not an isolated core gain; own CPU compilation overlaps part of decode. Same24 isolated mixed core2/3 text gates pass112cross/96self with code/prose C8task-geometric+0.529%/+1.115%. N actual26 code267.308/298.437/379.376/472.154 is cross-binary. Dedicated reference/safety proofs retain their epochs. See axes.json and R&D logs of 5 Nov 2026. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj03p BATCH48 grouped48: 43.63 -> 43.02/42.41 ms at1/2 (-1.4/-2.8%), same bits; gsj06a 84/84 texts, 24..48-row programs -2.1..-4.3% (R&D log, 4 Nov 2026). |
| --tp_front_branch | deepseek_v41_flash | 0..2 | 0 | Branch THIN attention mix coefficients; mode two also branches FFN coefficients. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj03p THIN C1 round 20.23 -> 19.94 ms (-1.4%), same bits; level2 20.12 ms (R&D log, 4 Nov 2026). S default remains0. |
| --tp_core_heads | deepseek_v41_flash | 0,8,..64 | 0 | Limit attention-core heads per block; zero uses the measured rule. | load, generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Must be a multiple of8; zero chooses per-shape policy. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj03p THIN C1 20.23 -> 20.22 ms at8 (-0.05%, noise), same bits (R&D log, 4 Nov 2026). |
| --tp_decode_round_once | deepseek_v41_flash | 0..1 | 0 | Sum published BF16 target partials in ascending-rank FP32 and round the result once. | load, generate, serve | TP4_EXL3 THIN/BATCH | precision up; changed target bits | G0; T | Nonzero startup requires TP4_EXL3, BF16 wire, tp_wide_exchange>=2 and wide_rows>8. Effective only on non-draft THIN/BATCH target completion, including prompt tails using those forms; draft and FULL/WIDE collectives retain old arithmetic. Preparation requires a BF16 four-rank ring, direct shared channels, BF16 payloads, no parallel publisher/local stub/host incoming routes; otherwise refuses. Enabled completion bypasses the old BF16 ring/CE completion paths, preserves READY/DONE sequencing, adds BF16 rank partials in ascending-rank FP32 and rounds once. Changes target bits; independent references required. Default0/current axes retain old sums; nonzero is a raw research option with no active exact/balanced/fast mapping (S main.c:1236; model_v41_program.c:1858). | source/models/deepseek_v41_flash/options/ds41f_options.c; N xd09_v7 same24/core2, RATE2/session0/learn1/costs14300,0,690 three-pass C1/C8 control0/candidate1/repeat0 tests pass each arm's 72 concurrent plus15 C1 text/native-count/finish comparisons per genre and exact control repeat. Candidate prose differs from legacy; code/structured match in these fixtures. Structured rates334.877/782.980 ->269.850/584.648, code241.247/448.561 ->198.730/345.576, prose170.027/469.349 ->139.366/351.201 tok/s (C1/C8). Candidate is about18-19% slower at C1 and23-25% slower at C8. Full-vocabulary deviation/quality capture was deferred. main 242e6ef contains this research implementation, but default0 remains; nonzero has no active axis mapping or default/merge recommendation. Inherited N evidence is not a new S qualification (R&D log, 5 Nov 2026 03:28; xd09_v7_budget/precision_serving_fair.json and control_repeat_fair.json). |
| --draft_bf16_rows | deepseek_v41_flash | 0..1 | 0 | Use BF16 rows for draft attention products. | load, generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; gsj10/12 versus07/08: prose C1 +2.6%, C8 -1.7%; code C1 -0.65%, C2 -2.5%; draft-only, 126/126 texts (R&D log, 4 Nov 2026). |
| --batch_draft_wide | deepseek_v41_flash | 0..3 | 3 | Widen draft work: one sums/posts, two products, three cores. | generate, serve | TP4_EXL3 BATCH | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; B; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; gsl05l3 level3 codeC8 641.6tok/s, proseC2/C4/C8 280.9/437.6/496.4; fixed-target texts retained; level3 became default after rl08 refs/window (R&D log, 4 Nov 2026). Joint epoch; isolated percentage not inferred. Without TP draft layers (7 Dec 2026), 2 and 3 also take the result card's own draft layers over all its rows (the shared expert over all rows, its routed experts and thin join a slab at a time; drafts only): 7 Dec 2026 (TP4_FITQ on the LDLQ-encoded map, 8-session BATCH at 65536 with sharded draft rows and no layers, Fraser T=0), 3 against 1: C1 271.1 tok/s at 16.53 ms a step (271.2, 16.53), C4 aggregate 462.3 at 38.04 ms (457.2, 38.32), C8 aggregate 575.0 at 59.28 ms and 4.460 tokens a step (557.1, 61.12, 4.458); every text_sha256 equal. TP4_A4NX's a4nx30 map: C1 260.1 at 16.97 ms (260.1, 16.98), C4 aggregate 443.5 at 38.48 ms (437.0, 38.74), C8 aggregate 563.4 at 60.82 ms and 4.463 tokens a step (546.6, 62.32, 4.443); every text_sha256 equal. Axis mapping: none; the default 3 on every BATCH row, 1 the fallback. |
| --draft_bf16_operands | deepseek_v41_flash | 0..1 | 0 | Use BF16 operands for class-80 draft quantized products. | load, generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; gsl03e serving proseC1 +0.1%, no BATCH win; THIN generate +5.9% in scoped probe, draft-only (R&D log, 4 Nov 2026). |
| --batch_grouped_rows | deepseek_v41_flash | 0..48 | 16 | Use grouped THIN trunk forms through this BATCH row count. | generate, serve | TP4_EXL3 BATCH | same bits | G0; T; B | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rj03p BATCH48 grouped16 38.44 versus grouped48 43.63 ms (-11.9%); same bits (R&D log, 4 Nov 2026). |
| --tp_ring_column_owners | deepseek_v41_flash | 0..1 | 1 | Assign BF16 ring ownership by column quarter for batch-independent addition order. | load, generate, serve | TP4_EXL3 THIN/BATCH | sum order | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; mc_check2 refs since7f9c389: 30K41eeb9c16e10, Fraser f49e8badff47; different from old row-owner sums (the R&D pipeline notes, 5 Nov 2026). |
| --tp_ring_live_rows | deepseek_v41_flash | 0..1 | 1 on TP4_FITQ2's BATCH, else 0 | Carry only the live rows of one user's BATCH step in the BF16 ring sums behind attention and behind the experts, where the program has more rows than the step. | load, generate, serve | BATCH on TP4_EXL3, TP4_A4NX, TP4_FITQ and TP4_FITQ2 with BF16 wire and column owners. Pipelines refuse 1 | same bits | G0 | Needs --tp_ring_column_owners=1; without it, and in thin steps, prompt chunks, the draft and the programs in which several users draft (99 of 100 of their steps are full), the sums carry all rows. TP4_FITQ2 BATCH at 1M (f2live, 28 Dec 2026, open window, two starts each), one user: 14.89 to 14.53 ms a round on the 2.60-bit map, 16.48 to 16.05 on the 3.25-bit map; the same answers. Other splits: not measured in the engine, so 0. | tests/engine/library/rings/live_rows_ring_card_test.c, ds41f_tp_fitq2_program_test. |
| --batch_step_us | engine | 0 off, or 1..1000000000 per program, distinct positive costs, at most 10 | Automatic for an ordered subset of at least two programs of a qualified TP4 map menu when policy and costs are omitted. An explicit 0 disables pricing | Supply per-program measured costs for the BATCH expected-token planner: its start. Each step moves its program's cost an eighth of the way to the time it took; a program that fewer than 8 steps took keeps its proportion to the one that just ran. | generate, serve | BATCH of the TP4 splits of a map (TP4_EXL3, TP4_A4NX, TP4_FITQ, TP4_FITQ2) | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; T; B; D | A sole0 explicitly disables the menu, including on unbatched shapes. Any multi-entry list containing0 refuses. Positive entries require batch_rows and exactly one distinct cost per BATCH program, ordered by row count then verifier count; duplicate prices refuse. With omitted policy/costs only, the measured EXL3 BF16/device-draft-5/reference/core2-or3 family and canonical rows8,8,12,12,16,24,32,48/verifiers1,2,2,4,4,4,8,8 receives19500,21500,28600,30000,32000,39000,46000,58000, and TP4_FITQ2's own rows8,8,8,12,16,24,32,48/verifiers1,2,4,4,4,4,8,8 its own14300,18800,19700,26300,30500,37400,44000,55500 (28 Dec 2026; the last two, of32 and48 rows, are estimates by the other menu's proportion: a step takes them from5 sessions on). --category=prose and structured name the split's same prices; --category=code names none and fixes the draft depth, as in v0.0.21-beta, which is not measured on TP4_FITQ2's menu. A list of two or more of a menu's programs in its order (its first ones, or those a serve keeps for its sessions) receives theirs. Explicit policy, a list with any other program, a reordered one or nonqualifying math gets no automatic costs, and the start says so. Explicit positive prices remain selectable; source/engine/runtime/scheduler/scheduler.c validates count. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --batch_verifiers | engine | 1..8, up to 16 on TP4_FITQ2 with --batch_draft_rows=1 and --tp_draft_layers=1, comma list of at most 10 | auto: rows/(draft_block+1), clamped to at least1 and available sessions/max8; in the concurrency=multiple set of the TP4 splits of a map 1,2,2,4,4,4,8,8, on TP4_FITQ2 1,2,4,4,4,4,8,8 (--batch_rows) | Supply each BATCH program's drafting-session capacity. Above eight, two successive groups share a target step and reuse draft scratch. A sole 16-row program with 16 verifiers runs anchors only. | generate, serve | BATCH of the TP4 splits of a map (TP4_EXL3, TP4_A4NX, TP4_FITQ, TP4_FITQ2) or the separately constrained original_batch pilot | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; T; B; D | Nonempty requires batch_rows and an entry for every BATCH program; extra trailing entries are ignored. Each used count must fit session_slots and each BATCH row/verifier pair must be unique. With the draft on the cards a step takes no more sessions than the program of the most rows verifies: more of them take turns, and the start says so. Attachment requires an idle, unstarted BATCH driver (source/engine/runtime/step/step_image_programs.c:177). | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --tp_wire_bf16 | deepseek_v41_flash | 0..1 | 0 | Round TP transport partials/sums to BF16; zero retains FP32 wire. | load, generate, serve | all admitted TP placements; nonzero refused on PP5 | lossy | G0; T | Nonzero requires an admitted TP placement and relaxed/fast numerics. PP5 and numerics=exact refuse it at startup, including EXL3. Original exact output shards require FP32 wire. | source/models/deepseek_v41_flash/options/ds41f_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --full_steps | engine | 0..1 | 1 | Use full programs behind the prefill front. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --prefill_first | engine | 0..1 | 0 | Prefer another session's wide/full prefill chunk before ordinary steps. | serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --prefill_prompt_chunks | engine | 0..1 | 1 for a TP split's THIN serve (no --batch_rows; one serving slot or several, 21 Dec 2026), whatever the concurrency axis; 0 elsewhere (BATCH, PP5's raw default); the axis base of PP5 (every row but the exact reference), PP5_A4NX and PP5_FITQ2 on serve 1; explicit values win | Keep runnable FULL/WIDE prompt chunks out of ordinary BATCH packing and out of other sessions' THIN decode steps, and retain decoder turns on forced landings. | serve | TP4 EXL3 BF16 BATCH and PP5 measured; the TP THIN default from the 7 Dec 2026 identity break (every TP split, TP4_A4NX measured); explicit selection on other admitted placements remains unqualified | same solo arithmetic; concurrent schedule selects solo prompt programs | G0; mixed96/96, donor423/423 and canonical2048/1024 | Explicit1 selects the measured first0/order0 guard. Category code/structured/prose/balanced, concurrency multiple, focus decode/balanced, accuracy-oriented profile candidate; strict original-reference exact remains held. PP5's axis base serves with 1 (v0.0.9-beta): short prompts arriving during a long prefill start within seconds, the long prompt shares the turns; explicit 0 mixes them. No concurrency axis value sets it on a TP split (7 Dec 2026): the code gives 1 on a THIN serve (concurrency=single's too), 0 on BATCH; one slot takes 1 too (21 Dec 2026): no other session's rows reach its steps, and the value is in the snapshot identity, so one slot and several keep one session folder. A prompt chunk never waits for another prompt to finish: the step after a chunk-ready prompt's turn is its chunk, chunks take turns by owner, and thin rows (a prompt's last rows and logits) still share steps with the decoders. | N round7 final guard: code C1 264.738 versus264.902, C8 stream84.009 versus84.965, aggregate633.350 versus652.906tok/s; C8 costs1.12%/3.00%, so default0 under owner delegation. Eight host progress regressions and20-request live identity/progress pass; initial stats schema mismatch is corrected in a saved-data audit and fresh progress gate. Final references/cold details are in N REPORT_v7.md. PP5 (R&D, 30 Nov 2026, L4 with the draft set (--draft_session_acceptance=6 --draft_block=7 --draft_positions=7) at 1M, 6 serving slots, off -> on): Fraser C4 aggregate 432.4 -> 446.7 tok/s, C6 438.9 -> 463.5, C1 181.1 -> 174.1 (at noise); 3 short Fraser prompts during a 262K prefill: their TTFT median/worst 55/62 s -> 5.6-6.3/6.5-6.8 s, the long prompt's 83 -> 95-102 s; outputs identical (5/5 fixed T=0 inputs and the mixed texts); confirmed on R5. TP THIN (7 Dec 2026, TP4_A4NX; the measured cells: docs/USAGE.md, --prefill_prompt_chunks): at 0 a decoders' THIN step ran a prompt's chunk rows in the thin program's forms, so a prompt admitted beside decoding sessions parted from its solo text; on the release branch's pre-fix executable (2.2 bpw map, 42 thin sessions) 16 of 16 streams sent 3 s apart equal to solo at 1 (2 of 16 at 0); in R&D (the 2.2 bpw map at --card_memory_kept_free_mib=1024, 40 thin sessions; 0 in brackets) eight streams at once 216.5 tok/s (216.5), sent 3 s apart 216.2 (178.9). |
| --draft_learned_acceptance | engine | 0..1 | EXL3 CLI1; other placements/API0 unless explicitly set | Update the draft policy's shared confidence table from outcomes. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --draft_session_acceptance | engine | 0 shared table;1 session ratio;2 log-odds shift;3 Platt scale+shift;4 shift+hindsight;5 full depth while measured match>=0.82;6 position-local EMA;7 middle scout;8 second-position scout;9 natural selector;10 conditional residual calibration;11 actual successful BATCH shape costs | 0; 6 on TP4_PRO with --focus=decode, on PP5_A4NX and PP5_FITQ2 but with --concurrency=multiple (6 there too with --focus=decode) and, on PP5_FITQ2's serve, with --concurrency=single | Scale proposal acceptance by the current session's measured outcomes. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Current S/main242e6ef accepts 0..11, default0. Modes6..11 are implemented:6 position-local EMA,7 middle scout,8 second-position scout,9 natural selector,10 conditional residual calibration,11 actual successful BATCH shape costs. Modes0..10 adjust draft-depth acceptance/calibration; mode11 additionally uses worker-private measured prices. They do not directly replace a target operator, but changed proposal depth can select different target widths/forms: draft-only classification requires target-bit preservation (gate D). Session acceptance is a measured-route modifier. No Original tuple selects6 after the decode win of TP4_PRO at pipeline depth 2 with 1 serving slot; banked PP5/session6 stays a raw alternative. Original TP4_PRO (pipeline depth 2, 1 serving slot) and PP5 (pipeline depth 8, 8 serving slots) decode routes retain0; structured stays0. PP5 depth5 session6 and TTFT10 observations remain unselected component metadata; no held tuple is admitted. The session6 proseC4 p90 TTFT cost is about26ms; session10 preserves that measured PP5 TTFT tail. EXL3 retains its recorded0/5 assignments; modes7..9 and11 remain explicit alternatives. Exact and prefill mappings are unchanged. Inherited N text/ID checks alone do not establish selected-logit invariance or a universal tuple. Mode11 has no new integration recommendation under the later N too-slow/no-merge review; parser availability is distinct from promotion (S main.c:857; engine.c:60-80; R&D log, 5 Nov 2026 03:34 and R&D logs, 5 Nov 2026 04:38). | source/engine/cli/cli_options.c; gxd01b session5+ties: code C8 724.8 versus661.5 (+9.6%); prose572.8 versus492.9 (+16.2%); code C1 240.9 versus244.8 (-1.6%); joint recipe (R&D log, 5 Nov 2026). |
| --batch_plan_ties | engine | 0..1 | 0 | Cut planned drafts only between unequal predicted reach. | generate, serve | TP4_EXL3 BATCH | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; B; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; gxd01b joint session5+ties results: code/prose C8 +9.6/+16.2%; isolated gain unmeasured (R&D log, 5 Nov 2026). |
| --draft_start_economic | engine | 0..1 | 1 | Start the device draft at policy depth instead of a single-proposal probe. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --draft_lone_fixed | engine | 0..1 | 1 | While one session's command is live, draft at the fixed depth where several sessions chose the rate objective (the one-session default); 0 keeps the rate objective. | generate, serve | the splits whose several sessions take the rate objective (TP4_EXL3, TP4_A4NX) on thin steps, without --draft_policy; ignored on BATCH and elsewhere | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Read at each step's make-up: an arriving command takes the next step; prefill never waits on it. | source/engine/cli/cli_options.c draft_lone_fixed_applied, source/engine/runtime/scheduler/scheduler_flights.c lone_session. TP4_A4NX 2.2 bpw 64K x 8 thin, 6 Dec 2026: Fraser C1 273.2 tok/s, 4.70 tokens a step (0: 248.1, 3.76); C8 214.4 in all (0: 216.4, within its batches' spread); T=0 texts equal 10/10 (the A4NX maps' validation run). |
| --draft_lone_rounds | engine | 0..1 | 0 | Set 1 to let a lone writer with --draft_policy=1 use the rate table for cut rounds. Set --draft_round_steps=2..4 and allow at least two pipeline steps. | generate, serve | PP5, PP5_A4NX and PP5_FITQ2 | same bits | G0 | Two live sessions restore the cost objective. Modes 10 and 11 keep one step. The command end and a move between queues both wait for void steps. With 1 the live counters rounds_in_several_steps and void_steps count cuts and discarded steps. | cli_options.c and engine_pair_test. |
| --draft_round_steps | engine | 1..4 | 2 on PP5 (its axis base) and on PP5_FITQ2's serve with --concurrency=single; 1 otherwise | Cut a lone session's round (its anchor and the drafts behind it) into up to so many steps that set out together and follow each other down the pipeline, so that a refused draft ends the round with the step that holds it and the next round sets out sooner. The cut is the one with the most expected tokens a microsecond by the drafts' confidences, each step priced by a lone PP5 round's measured time for its rows. | generate, serve | PP5, PP5_A4NX and PP5_FITQ2 with --pipeline_steps=2 or more and --draft_policy=2 (also 1 with --draft_lone_rounds=1), while one session is live; one step a round with two sessions or more, on BATCH and on --draft_session_acceptance=10 or 11 | draft-only: the verified tokens are the target's whatever the cut | G0; D | The steps behind a refused draft are void: they land in their order and their rows are written over. A command's end waits for its void steps, and so does the session's next step where that goes by the cards' other queue (--decode_lane), which nothing orders with them. | source/engine/runtime/scheduler/scheduler_flights.c round_continued, source/engine/runtime/speculation/draft_policy.c draft_round_cut. PP5 at its default start (R5, 6 serving slots at 1M, 1214), 48 prompts of six kinds, one step a round -> 2: one stream 135.3 -> 141.8 tok/s at T=0, 125.2 -> 130.4 at T=1; two streams 224.5 -> 224.1 and 210.6 -> 210.1; six at T=0 341.6 -> 341.7; every text equal (20 Dec 2026). PP5's axis base sets it, not concurrency=single alone: a faster path with identical texts is the default (owner, 29 Oct 2026), and two and six streams are level. |
| --chunks_in_flight | engine | 1..8 | 1 | Bound chunk steps in flight; one uses the exact cone planner. | generate, serve | all placements/recipes | same bits in the rc02ab recipe; TP4_FITQ: 2 gives other prefill bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; rc02ab exact1 versus2: 30K11.859 ->9.430 s, Fraser2.431 ->1.857 s; same bits in that recipe (R&D log, 2 Nov 2026).; KILLED on TP4_FITQ (t3a, v3 map, 256K, 1,024 wide rows, 1 session, 13 Dec 2026): 2 gave 50K 16.39 s against the controls' 14.77 s (+11 %) and a different probe50k text (88f98fb5 against aecdb0ff), so not the same bits there. |
| --prefill_margin | engine | 1..3967 | 127 | Keep this many full rows beyond the prefill cone. | generate, serve | all placements/recipes | same bits on TP4_EXL3 (joint recipe); TP4_FITQ unmeasured | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; rc02ab margin127 exact plan: 30K about -1.0 s; joint recipe, same bits (R&D log, 2 Nov 2026). |
| --prefill_fast_plan | engine | 0..1 | 0 | Choose the largest fitting prefill program instead of the exact plan. | generate, serve | all placements/recipes | sum order | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --prefill_join_tail | engine | 0..3 | 3 on TP4_FITQ2 with --exactness=fast at 4096 rows, else 0 | 1 joins a lone cold text prompt's tail in a 1,920 or 640 row full step. 2 also takes 65 to 2,047 rows before the draw in one padded full step. The pass keeps the decoder window at the last whole prefix granule. The drawing row runs separately. 3 ends prompts of 2,562–2,817 or at least 3,842 tokens with one merged step. With bit 32 of --prefill_fast_math also 281–320 and 327–513, and from 2,818. A sum card adds 514–2,561. It prices the preceding fronts and rounds the first one up. | generate, serve, capture | TP4_FITQ2 | other bits possible, separate snapshot identity | G0 | Uncapped exact plan, full steps at --wide_rows=2048 (4096 for 3). Modes 2 and 3 require the prefill cone and exclude active --prefill_shared_chunks=1. Fast leaves the join off with shared BATCH chunks. | scheduler_flights.c, prefill_chunks_test. Experimental. |
| --prefill_taper | engine | 0..1 | 1 on pp5 and pp5_fitq2 serves with shared chunks and --wide_rows=1024, else 0 | A lone cold text prompt of one to two wide chunks with no front takes 320 rows early, then 256 and 192 where they fit. | generate, serve | PP5, PP5_FITQ2 | reference order | G0 | Shared chunks, full steps and --wide_rows=1024. | scheduler_flights.c, prefill_chunks_test. A cold prompt of 2,000 tokens, 1M, 29 Dec 2026: PP5 699 to 669 ms, PP5_FITQ2 632 to 609 ms, the same bits. |
| --prefill_order | engine | 0 round-robin chunks;1 command arrival order;2 shortest remaining prompt;3 shortest with concurrent short residuals;4 order 3 with equal prompts finished one after another | 3 on the TP4 map BATCH serve axis rows. Without an order word, 2 with the qualified 1024-row cap, one round and no waiters, otherwise 0 | Choose round-robin chunks, command arrival order, shortest remaining prompt or shared short residuals. Orders 2 and 3 share chunks round-robin among prompts with about as many tokens left (the leader, the prompt with the fewest left, and those within the smaller of an eighth of its whole length and its own left, at least one wide chunk, of its left), so none takes a chunk ahead of a prompt with fewer left outside that band; 4 keeps v0.0.9's serial ties: finishes equal prompts one after another, a better median first token and a worse worst. | serve | all placements/recipes | same bits | G0 | Orders 3 and 4 require the qualified TP4 map BF16 BATCH recipe; rejects prefix_reuse_exact1/2, session_fork1 and prefill_prefix_stable1. An explicit order overrides the axis choice. | source/engine/cli/cli_options.c; N xd13/frozen24 prefix_reuse1 same-binary order2->0 warm-code probe: C1/C2/C4/C8 TTFT medians15.348/26.221/52.603/131.152->15.295/26.310/42.449/55.001ms; following-token rates268.148/347.388/448.756/541.992->268.891/347.679/530.509/722.848tok/s. Each arm has47 strict records with paired cache classes and equal T0 text/native-count/finish; candidate follows control by44.0-44.5s. BATCH8 one-owner C1 is not THIN. Actual fixed0/session0/learn1/costs14300,0,690/core2 has no batch_step_us menu. Code-only warm TTFT/decode evidence, not all-category, mixed, long-prompt continuity or a changed S default/axis (R&D logs, 5 Nov 2026 05:17,05:32; evidence/xd13_v1_measure/warm_order_ttft.json). Branch-only N isolated8dd9dfc/main39980 adds order3: short no-chunk residuals fitting the prepared THIN budget share a head thin turn, retaining order2 fairness, long chunks and decode-due exclusions. CLI requires qualified bounded_batch1024/BF16 row-independent family and prefix_reuse_exact0; generic API fixtures are not broader CLI admission. Future P/Q join must also exclude stable1 canonical form even global exact0/fork0, and fork1/global0, until their cold-plan proof. Preserve prior automatic0/2 outcomes or refusals. Three builds,123parser cases, focused ASan/TSan and87CUDA-image identity pass; paired xd18 on frozen35 passes both-width reference stages; complete cross-order/Fraser/warm review and a new-default three-pass gate remain separate. S accepts0..2; no axis enables3 (R&D log, 5 Nov 2026 13:02,13:29; R&D log, 5 Nov 2026 12:41). N xd18/frozen35 completes255responses(40coldmixed,74Fraser,141warm) plusboth-width references with observed outputs/counts/request identities equal. Order2->3 warmC4/C8codeTTFT52.731/127.670->42.439/54.534ms, aggregate427.096/516.019->471.466/610.583tok/s. Matchedorder0C4/C8TTFT41.916/54.317ms; code3stays+0.523/+0.217ms aboveit. Strict coldgap468.254->470.319ms andFraserC4/C8median4104.95/7628.50->4110.40/7632.40ms FAIL; no tolerance/default pass. This is35RATE2/canonical-menu data, not pure37/defaultthree-pass qualification. S stilldoesnotparse3 orselectit (R&D log, 5 Nov 2026 14:55; xd18saved-dataanalysis).  N four-commit integration487000f/6c2aa48/3d1c9ec/a110d06 now accepts3 within that gate; no axis selects3. Pure37 xd20 warm C4/C8 code throughput improves7.856%/16.844% versus2; C2/cold gates fail, so automatic2 remains. |
| --prefill_order_wait | engine | 0..1024 | 16 | Bound shortest-order waiting in serving scheduler ticks. | serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --prefill_chat_turns | engine | 0..1 | 0 | 1: where every prompt being read goes on with a kept prefix by at most two wide chunks of new rows (2,048 at --wide_rows=1024), and not all by as many, the one with the fewest rows left goes first in the next shared chunk, the prompt in turn in every eighth such chunk, and the chunks hold at most half a wide chunk's rows while three and a half wide chunks and more wait. On the turns that are the prompts' alone: with the decode lane, or while nobody decodes. Beside a prompt without a prefix or a longer one, and between equals, the turns stay as they are. A short turn's answer begins sooner, a longer one's among them can begin later. | serve | PP5, PP5_FITQ2 | same bits: a row's arithmetic follows neither its chunk's size nor the rows beside it | G0 | With --prefill_mixed_chunks=1 or 2, --prefill_ladder_halves=1, --prefill_lead_chunks=1 and a full step of half --wide_rows (128 or more; above 1,536 with --prefill_ladder_1024=1) alone; --prefill_ladder_halves=1 adds the chunks of 512 and 128 rows to every prompt's. | source/engine/runtime/scheduler/scheduler_flights.c (chat_owner); tests/engine/runtime/scheduler/prefill_interleave_test.c (chat_turns_run). |
| --prefill_lead_chunks | engine | 1..4 | 1; 3 with focus=ttft on PP5's serve; explicit values win | Of two or more prompts with wide or full chunks, the one with the fewest rows left takes this many chunks a turn, every other prompt one: the first answer comes sooner, the last one later, and the total rate falls a little; never one prompt after another; outputs the same on every value. | serve | all placements; measured on PP5 | same bits | G0 | A row's bits depend neither on the turns nor on where its prompt's chunks begin, which shared chunks can move; 1 is the turns, a chunk each. PP5's focus=ttft gives 3 on serve: with two cold prompts of 53,865 tokens the first one answers after 13.9 s, not 19.3, the last one after 19.7 s, not 19.5, and both together run at 5,458 tok/s, not 5,535; the other splits are not measured and keep 1. No effect on one prompt alone, with --prefill_order other than 0, or while --prefill_decode_rows cuts the chunks beside decoding sessions; startup then prints `prefill lead chunks: N without effect` and why. | source/engine/runtime/scheduler/scheduler_flights.c (chunk_turn_after); test: prefill_interleave_test (lead_prompts_run). PP5 R5, six sessions of 1M, cold prompts of 53,865 tokens at once with shared chunks, 22 Dec 2026, 1 / 2 / 3 chunks: two prompts, first token of the first 19.3 / 15.2 / 13.9 s and of the last 19.5 / 19.5 / 19.7 s, 5,535 / 5,517 / 5,458 tok/s together; four prompts, the first 37.1 / 27.0 / 22.7 s, the mean 37.8 / 34.8 / 32.9 s, the last 38.1 / 38.5 / 38.8 s, 5,649 / 5,598 / 5,553 tok/s. |
| --prefill_shared_chunks | engine | 0..1 | 1 on eligible pipeline serves in reference order, 0 otherwise. TP4_FITQ2 BATCH stays off pending bit and timing checks | 1 lets several prompts fill a wide or full chunk. A pipeline uses up to its share of the remaining rows. BATCH keeps each row in the form of its own plan, with separate front and full rows. | generate, serve | PP5, PP5_FITQ2, PP4_FITQ2, TP4_FITQ2 BATCH serve | same bits on eligible pipelines. Experimental on BATCH | G0. Reference CMP order and exact plan with one chunk in flight. Pipelines need uncapped turns and reserved chunks with several slots. BATCH needs the shortest-first recipe without mixed chunks, ladder halves or thin-tail programs | Several prompts that arrive together, and prompts of 1,000 to 10,000 tokens alone. With 0 a prompt of 500 tokens took seven chunks of 64 rows and seven steps of 8, alone in each. The state differs in bytes no later row reads: compressor slots already pooled and ring rows older than the window. | source/engine/runtime/scheduler/scheduler_flights.c (shared_flight_taken, shared_chunk_rows); test: prefill_interleave_test (shared_chunks_run). PP5 R5, six sessions of 1M, cold prompts at once, 22 Dec 2026, 0 -> 1, first token of the last prompt: 1 x 500 tokens 0.305 -> 0.252 s, 1 x 2,000 1.001 -> 0.745, 4 x 500 1.009 -> 0.854, 8 x 500 2.165 -> 1.587, 4 x 2,000 2.922 -> 2.491, 8 x 2,000 6.314 -> 4.264, 24 x 2,000 25.0 -> 12.0; 613 of 613 answers the same. |
| --prefill_mixed_chunks | engine | 0..2 | with shared chunks 1 on PP5 and 2 on PP5_FITQ2, otherwise 0. PP5's --focus=prefill gives a serve 0. Explicit values win | 1: a short prompt's chunk beside a long prompt takes the long one's next rows too, so it is one large chunk, not a row of small ones with a chunk of the long prompt behind each; its last rows go right behind it. 2: as 1, and beside a prompt with more than four times its new tokens still to read a prompt of at least three chunks takes up to eight of them a turn in place of one, from its second turn on, while it has the fewest tokens left. 0: a chunk holds rows of prompts before their last 2,541 tokens or of prompts within them, never both. | serve | PP5, PP5_FITQ2 | same bits: a row's arithmetic follows neither its launch's row count nor the rows beside it; the decoder layers skip the long prompt's rows, whose output there nothing reads | G0; 1 and 2 need --prefill_shared_chunks=1; 2 has no turns of its own where --prefill_lead_chunks is above 1 | A short prompt, a follow-up or a picture behind a long prompt: 869 tokens 3 s behind 53,864 have their first token after 1.33 s in place of 2.50 s. A long prompt read beside others can end 1 to 4 % later; six conversations of several turns: 57.9 -> 61.4 tok/s an answer, a request's whole time 2.77 -> 2.63 s; with a prompt of 32,398 tokens among them 60.2 -> 58.8 tok/s and 3.52 -> 3.34 s; a prompt read alone keeps the chunks of 0. PP5_FITQ2 gives shorter prompts earlier first tokens at a small cost to writers. PP5_FITQ2, 3.25 map, 16 sessions of 1M, two starts each, 28 Dec 2026, 1 -> 2: three prompts of 8,000 tokens behind one of 60,000 have their first token (median) after 6.22 -> 4.16 s without writers, 11.92 -> 7.61 s beside four and 11.58 -> 7.48 s beside eight, none of the prompts later; four writers make 232.7 -> 230.5 tok/s together meanwhile, eight 305.1 -> 300.4. | source/engine/runtime/scheduler/scheduler_flights.c (shared_flight_taken, shared_chunk_kind, ending_prompt); test: prefill_interleave_test (mixed_chunks_run, mixed_first_run, mixed_follower_run, mixed_turns_run). |
| --prefill_decode_every | engine | 0..64 | 0 | After this many head chunks one step of the decoding sessions comes first (on BATCH at most 8 of them, those that waited longest); with --prefill_decode_rows a whole decode round; zero disables it. | serve | all placements/recipes | same bits | G0 | Nonzero requires prefill_order=1 or2; order0 refuses at engine creation. Old implementation has whole-chunk gaps; no bounded-pause guarantee. | source/engine/cli/cli_options.c; gsk13 order2/every1:short post-first11.45 ->9.25s,longTTFT13.93 ->14.83s; FraserC4/C8 TTFT3745/6763 ->3814/6994ms;20/20 text agreement; remains off (R&D log, 4 Nov 2026). |
| --prefill_decode_waiters | engine | 0 or1 | 0 | Keep whole chunks/one round while multiple prompts wait. | serve | all placements with exact one-flight prefill | same bits | G0 | The TP4 map BATCH serve axes supply a cap of 1024, one round, no waiters and order 3. An explicit setting wins. | Gxp31 waiter512/4:0.470s max content gap, worst TTFT ratio1.07907 including all three arrivals; C8 E2E368.24tok/s. Fixed1024/1/waiters0 selected with ratio1.07868 and pilot C8 E2E373.41. These are joint policies, not an isolated waiter gain (R&D log, 5 Nov 2026 19:14). |
| --prefill_focus_share | engine | 0..1 | 0 | Set 1 to choose the decode share beside a prompt by focus on eligible BATCH and multi-session THIN serves. Decode gets 60 percent, prefill 22 and other focuses 40. | serve | TP4_FITQ2 | same bits | G0 | An explicit --prefill_decode_share wins. With 0 keep the usual 30 for BATCH, 22 there with focus prefill or ttft, and 20 for THIN. The share requires a decode cap. | cli_axes.c and session_defaults. |
| --prefill_decode_share | engine | 0..100 | With an active cap on qualified BATCH, 30 on TP4_FITQ2 (22 with --focus=prefill or ttft) and 20 on other TP4 maps. With a cap on eligible multi-session TP4 map THIN, 20. Otherwise 0 | Add ordinary decode rounds behind a capped chunk as long as decoding takes at most so many percent of the measured time beside the prompt, at least `--prefill_decode_rounds` of them. | serve | as --prefill_decode_rows: exact one-flight prefill; automatic only where --prefill_decode_rows is | same bits: only the turns follow the clock, every step's programs and rows are one round's | G0 | No effect without --prefill_decode_rows or while several prompts wait under --prefill_decode_waiters=1. Beside a TP4_FITQ decode lane (--decode_lane) no rounds join a chunk: while a decoder is on the lane, the prompts' queue holds its next step after each chunk for share / (100 - share) of the chunk's time, with one prompt step in flight. 20 leaves a prompt at least 80 % of the time where the rounds asked for fit in the rest. On BATCH a round of 17 to 32 decoding sessions is 3 or 4 steps, which do not beside 1,024-row chunks: the prompt keeps about 74 % and 68 % (by a chunk of 316 ms and steps of 37.8 ms). 0: the old count alone. | TP4_FITQ, 1214, four sessions at 1M, 20 Dec 2026, T=0, beside a cold 54K prompt, 0 -> 20. K3 map, thin steps, 2,048-row chunks, expert rotation 2: one decoder 3.7 to 3.8 -> 23.1 to 23.8 tok/s, the prompt 3,507 to 3,534 -> 2,955 to 2,976 tok/s; two decoders 3.3 to 3.7 and 1.3 to 1.4 -> 21.9 and 10.6 to 10.7, the prompt 3,488 to 3,513 -> 2,950 to 2,958. Hybrid map, BATCH with 1,024-row chunks, the rest of a round not yet carried over to the next chunk: one decoder 7.4 to 7.7 -> 25.1 to 25.3, the prompt 3,096 to 3,102 -> 2,693 to 2,698; three together 27.9 -> 52.6, the prompt 2,953 -> 2,737; four streams without a prompt 221.3 to 222.1 -> 222.0 to 222.2. Every text the same as with 0. TP4_FITQ2, 1214, BATCH, four sessions at 1M, 1,024-row chunks beside users, 27 Dec 2026 (f2share1, open window, two starts each), three users decoding beside a cold 60K prompt, 20 -> 22: 42.8 -> 46.8 tok/s together, the prompt 3,898 -> 3,803 tok/s, the longest gap 389 -> 390 ms; beside an 8K prompt 50.6 -> 54.3 and 2,578 -> 2,511. --exl3_expert_rotation=3 --tp_draft_layers=0 --engram_ahead=0 --tp_split_overlap=7 with 20 (--wide_rows=1024 by its fit): 44.9 and 3,531 tok/s, 431 ms; 46.4 and 2,325. 23: 49.0 and 3,753; 26: 55.5 and 3,609. Measured with --prefill_tail_rows=128 and --routed_first=0. TP4_FITQ2, 2.60 bpw map, BATCH, four sessions of 1M, 1,024-row chunks beside users, 29 Dec 2026 (share23, a comparison while other work ran on the machine, one start and two prompts each), three users, a story each at T=0, beside a cold 60K prompt, 22, 30, 40 and 60: 65, 91, 123 and 189 tok/s together, the prompt's first token after 15.7, 17.5, 20.5 and 30.9 s, the longest gap 383 to 385 ms, every text the same. 40 is the next step for the users. |
| --prefill_decode_rounds | engine | 1..64 | 1 | Run this many ordinary decode rounds between capped chunks (on BATCH a round of more than 8 decoding sessions is as many steps as seat each of them once; at most 64 steps in all). | serve | all placements with exact one-flight prefill | same bits | G0 | Requires M burst/fairness fix; bound not a TTFT guarantee. With cap 0 the raw defaults are one round, no waiters and order 0. An order from the axes or the command still applies. | Gxp33 fixed1024/1:0.477757s maximum gap, together short/long TTFT3.92157/15.38475s, short post-first completion7.76530s. Gxp26 actual default:0.476522s gap; refs/mixed/decode identity pass. Joint-policy scope (R&D log, 5 Nov 2026 19:14). t7c (TP4_FITQ thin, 131K, --wide_rows=1024, 13 Dec 2026): 1 with --prefill_decode_rows=1024 (the wide rows) gave the decoding stream 5.2-5.4 tok/s beside two cold 50K prompts against 2.8-3.1, texts equal. 1 with --prefill_decode_rows=2048 (t5a, TP4_FITQ, 14 Dec 2026, 65536 x 3 thin slots, --wide_rows=2048), which every thin serve of several sessions takes by itself since --prefill_decode_share: the decoding stream 2.50-2.77 tok/s against 1.43-1.69, texts equal. |
| --prefill_chunk_rows | engine | parser0..4096; nonzero multiple256 and <=wide_rows; measured scope<=2048 | 0 | Cap all exact-plan prefill chunks. | generate, serve | all placements with exact one-flight prefill | same bits in the fixed-cap references; TP4_FITQ: the chunk's rows move prefill bits | G0 | Requires chunks_in_flight1, prefill_fast_plan0; reject with P exact reuse until combined proof. | Fixed-cap solo references pass. M7d86c45 default passes three reference fixtures and15/15mixed texts; this is not blanket proof of every cap/placement (R&D log, 5 Nov 2026 19:14). TP4_FITQ probe50k T=0 (nsg512, 13 Dec 2026): 512 88f98fb5 against 1,024's aecdb0ff. |
| --prefill_decode_rows | engine | parser0..4096; nonzero multiple256 and <=wide_rows; measured scope<=2048 | auto:1024 for qualified BATCH serve, at 2,048 wide rows too (tp4_fitq2's default); --wide_rows for a TP4_EXL3, TP4_A4NX, TP4_FITQ or TP4_FITQ2 THIN serve of several sessions (no chunk is cut, --prefill_decode_share's rounds run between them);0 otherwise | Cap prefill chunks while decoders are active. | serve | Exact one-flight prefill. The automatic cap applies to qualified TP4 map BATCH at 1024 or 2048 wide rows and to eligible multi-session TP4 map THIN | same bits | G0 | Automatic BATCH selection needs a TP4 map, BF16 wire with column owners, 1024 or 2048 wide rows, full steps, TC MoE, trunk MMA, prefill_first=1, batch_thin_bits=1 and the exact one-flight plan. For THIN with several sessions on a TP4 map, the automatic cap needs full steps, a nonzero wide width in whole granules and no stable prefix, exact reuse or fork. Positive cap enables fair decode cursor even when nonbinding. Nonzero cap refused with exact prefix reuse. | M7d86c45/gxp26 actual default1024/1/waiters0/order2:0.476522s gap; Fraser C1/C4/C8 TTFT1569.6/4106.4/7631.6ms; aggregate E2E205.09/317.50/373.37tok/s versus old order2 C4/C8 320.79/384.30. Both reference widths,15/15mixed and141/141decode pairs pass; THIN/generate unchanged. Joint policy, not an isolated cap gain (R&D log, 5 Nov 2026 19:14). t7c (TP4_FITQ thin, 131K, --wide_rows=1024, 13 Dec 2026, ctl/on/on/ctl with --prefill_decode_rounds=1): a cap equal to the wide rows never binds; the decoding stream beside two cold 50K prompts 5.2-5.4 tok/s against 2.8-3.1, texts equal, the prompts' mean wall equal (29.49 against 29.50 s) but their spread 10.2-10.3 % against 5.3-5.4 %. t5a (65536 x 3 thin slots, --wide_rows=2048, 14 Dec 2026, ctl/on/on/ctl at 2048/1): the decoding stream 2.50-2.77 tok/s against 1.43-1.69, its largest gap 0.88 s against 1.33-1.34 s, every text equal, the prompts' mean wall 26.01 s against 26.59 s, the later prompt 27.2 s against 26.6 s: every thin serve of several sessions on a TP4 split of a map takes the wide rows with --prefill_decode_rounds=1 by itself; BATCH has its 1024/1 with every --focus. A cap below the wide rows cuts a prompt's chunks and so its bits. |
| --prefill_cone_skip | engine | 0 none;1 dead rows of the decoder's attention cores, of a CMP card's wide trunks and of the routed experts;2 last-row cone;3 mode1 with every trunk | 1 | Skip dead cone work; modes two/three extend the retained optimization. The routed experts skip on every placement but the tensor splits of the original weights (TP4_PRO and both TP2 splits), whose shards take every row: an EXL3, A4NX or FITQ map's (on the four-card splits with --exl3_tc_moe=1), a FITQ 2.0 folder's, and the original ones of PP5, PP5_A4NX and PP5_FITQ2. A PRO card's trunks take every row. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --prefill_pairs | engine | 0..1 | 1 on the measured cold menus when graphs fit, otherwise 0 | Overlap the sums of two small FULL steps with work on the other step. Keep the original cut and use separate programs for 128+64, 128+128, 256+128 and 320+64. | serve | TP4_FITQ2 BATCH | same bits | G0 | One cold text owner, ordinary 448 split, exact plan without a chunk cap. Defaults require 1M context, device drafts, step graphs and 656 MiB above reserve per rank. With ordinary math use four slots at 4096 rows with a sum card. At 2048 without one use four fitted slots on a narrow map with joined tails off or one fitted slot on a wide map. At 2048 without a sum card fast math 17 qualifies for one explicit slot. | source/engine/runtime/scheduler/scheduler_flights.c. MEASURED 1 Jan 2027, four CMP at 150 W. Equal sampled logits with the guarded ladder and the larger final batch. |
| --prefill_tail_rows | engine | 0,128,320,448 | auto:0 if inapplicable;448 THIN wide>=2048 and on TP4_FITQ2 BATCH;128 otherwise | Prepare 128/320/448-row full tail programs; zero disables them. | generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T; F | Nonzero only128/320/448; requires TP4_EXL3, chunks_in_flight1, fast_plan0, full_steps1, wide_rows>=1024, TC MoE and trunk MMA. | source/engine/cli/cli_options.c; gsk01 448 versus320 THIN: 2K1696 ->1722 tok/s, cold3798 ->3818; same bits. BATCH defaults128 for memory (R&D log, 4 Nov 2026), but on TP4_FITQ2: 4 sessions of 1M at 2,048 rows, prompts of 471 to 59,189 tokens and next turns of 613 to 8,029: 54 to 180 ms sooner where their last chunks change, the same where they do not (27 Dec 2026); 80 MiB more a card, the host fit holds as many sessions at 64K, 128K, 256K, 512K, 768K and 1M. |
| --prefill_ladder_1024 | engine | 0..1 | 1 | Add 1024-row programs below larger wide programs. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; ri01 with front_tail: 30K -82 ms; same bits, joint recipe (R&D log, 4 Nov 2026). |
| --prefill_ladder_1536 | engine | 0..2 | 2 on automatic pair menus except four slots at 2048, otherwise 1 | 1 adds 1536-row programs below larger wide programs. 2 also prepares a second FULL on TP4_FITQ2 BATCH at 2048 or 4096 wide and 448 tail rows. Only the first chunk of a lone cold text prompt with sufficient marked dead rows can use it. Budget one extra graph set. 1 restores the ordinary ladder. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; ri06 1905-token prompt -84 ms; same bits (R&D log, 4 Nov 2026). |
| --prefill_ladder_fine | engine | 0..1 | auto:1 if wide>=2048 and THIN;0 otherwise | Add 1792/1280/768-row exact-plan programs. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; ri07/gsi10 THIN cold prefill +0.8%, about200 MiB/card extra; same bits (R&D log, 4 Nov 2026). |
| --prefill_ladder_halves | engine | 0..1 | 0 | 1: behind each chunk size of the ladder its half, where the next size is a quarter of it: 1,024, 512, 256, 128 and 64 rows in place of 1,024, 256 and 64. 0: the ladder alone. | generate, serve | PP5, PP5_FITQ2 | same bits: a row's arithmetic follows neither its launch's row count nor the rows beside it | G0; needs --prefill_shared_chunks=1 | A shared chunk takes the largest program that a fifth of the rows left fills, so a prompt's last 5,000 rows go in chunks of 256 and 64; with the halves some of them go in 512 and 128. Two to four programs more in each card's memory. | source/engine/cli/cli_engine_start.c (serve_programs_choose); test: prefill_interleave_test (shared_chunks_run). Not measured on cards. |
| --prefill_front_tail | engine | 0..2 | auto:2 with448 tail;1 with other tail;0 otherwise | Use tail programs for the front region; two also uses the longer full tails. | generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T; F | Nonzero requires a tail program. | source/engine/cli/cli_options.c; rk04k THIN with448 tail: 30K8.214 ->8.190 s; same bits (R&D log, 4 Nov 2026). |
| --prefill_tail_overlay | deepseek_v41_flash | 0..1 | 1 | Overlay tail TC MoE workspace on prefill workspace. | generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; 320-tail workspace -244 MiB/card; same launches/bits (R&D log, 4 Nov 2026). |
| --prefill_tail_sets | deepseek_v41_flash | 0..1 | 1 | Run tail trunk products over their 64-row groups in one launch. | generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; rk03c 2K prompt -12 ms at320 tail, -15 ms at448; same bits (R&D log, 4 Nov 2026). |
| --prefill_thin_tail | engine | 0..2 | 2 on the four-slot TP4_FITQ2 BATCH recipe and the one-slot menus of --prefill_pairs when they fit, 1 with tail and THIN, 0 otherwise | 2 keeps the 32- and 48-row programs for a lone cold text prompt. Writers and cache hits keep the decode limit. 0 keeps the old BATCH menu. 1 uses 16..56-row THIN programs below a 64-row tail. | generate, serve | 2 on TP4_FITQ2 BATCH serve with device drafts, separate chunks and the ordinary exact plan | Same sampled logits | G0, T, F | Needs a tail program. Automatic 2 follows the fit, including max. Explicit 2 accepts one or four explicit slots. With one slot keep the eight-row decode limit and one verifier per program. A fitted single slot on the wide map at 1M can use the automatic setting at max. | MEASURED 1 Jan 2027, 2.60 bpw, four CMP at 150 W, four 1M sessions, 2048 rows. First token, mode 0 to 2 in ms [tok/s] by length. 40 from 50.68 [789] to 41.75 [958], 100 from 114.38 [874] to 106.99 [935], 300 from 292.21 [1027] to 278.79 [1076], 500 from 261.42 [1913] to 248.84 [2009], 1000 from 435.09 [2298] to 425.49 [2350], 2000 from 627.28 [3188] to 627.42 [3188], 2700 from 989.57 [2728] to 986.42 [2737]. Longest writer gap in ms at 500 from 213.3 to 215.8 and at 2000 from 304.9 to 304.5. Equal writer texts and sampled logit bytes, planted bit caught. Cost 88..90 MiB per card. |
| --prefill_dead_halves | deepseek_v41_flash | 0..2 | 2 | Trim cone-dead sums; mode two also trims dead copies. | generate, serve | TP4_EXL3 THIN/BATCH | same bits | G0; T | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/models/deepseek_v41_flash/options/ds41f_options.c; ri01 mode1 Fraser -76ms,30K -68ms; joint mode7+pool+dead2 Fraser -117ms/30K -276ms; same bits (R&D log, 4 Nov 2026). |
| --prefix_reuse | engine | 0..1 | 1 | Reuse eligible cached prompt prefixes instead of prefilling cold. | serve | all placements/recipes | sum order (cross-plan risk; see P) | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; xc01 baseline: cold-solo TTFT median0.712954s versus legacy repeat0.014448s; repeat text matches cold14/16. 25005-token cold7.697177s versus repeat0.015356s agrees; 6004-token repeat differs. Observed speed/identity tradeoff, not exact-cache qualification (R&D log, 4 Nov 2026 16:07; baseline_repeat_cost.json). |
| --prefix_reuse_tokens | engine | 0..the model's context | 0 on PP5, PP5_A4NX and PP5_FITQ2 (their axis bases on serve; every PP5 row but the exact reference); 64 (the least wide step's rows) on the TP splits and with --axes=off; explicit values win | Reuse a slot's kept prompt prefix only where it holds at least this many tokens; a shorter one (BOS and role tokens) is read again with the prompt, except on TP4_FITQ, and on TP4_EXL3 with --exl3_expert_rotation=3 (its default), where thin steps read it and would read it in the prompt's cold read too (a prompt of at most 64 tokens): the kept tokens hold the cold read's bits. A token of the answer may still be drawn in the one-row or the several-row head form, as with drafts in general, about 2 millionths apart, so a near tie at T=0 could go the other way. 0: any. | serve | all placements/recipes | sum order (cross-plan risk; see P) | PP5's and PP5_A4NX's axis bases, the second PP5_FITQ2's too, 0; no axis value sets it (it keeps the cold bits of a few shared tokens on the TP splits, not a speed) | With --prefix_reuse=1. PP5 and PP5_A4NX reuse any kept prefix, as v0.0.15 did: at 64 PP5 read its short kept prefixes again (MIA's 24, 38 and 30 tokens), so the v0.0.16 README's MIA first token at one stream went 0.02 -> 0.05 to 0.06 s and code at six streams 489.9 -> 351.2 tok/s, and its T=0 texts keep their bits behind a short kept prefix (below). The cost of 64 falls on short repeated prompts, read whole again (PP5: first token 0.015..0.018 -> 0.037..0.055 s, reuse1); behind a long prompt it is the few kept tokens, about 0.04 s of 17 s on 58,715 tokens (queue5). A kept prefix of fewer rows than the least wide step was read by thin steps in one request and in a chunk in another, and the prompt's T=0 text then followed the request before it: below this it is read with the prompt's own plan, at most 63 rows more to read. Longer kept prefixes (a conversation's next turn) are reused as before. | source/engine/server/server.c (server_prefix_kept_mode); test: serving_snapshots_test. queue3 (TP4_FITQ K3, one slot, T=0, 21 Dec 2026): a 58,715-token prompt behind 2 kept tokens gave ea150220 after a 1,207-token request and 67bf9cdc after a 19-token one, each 2 of 2; read cold, c44c115c. queue5 (the same change on e228360b): at 64, queue3's four runs read the long prompt from 0 cached tokens and all gave c44c115c, first token 17.024..17.103 s (16.984..17.069 s reusing 2 in queue3). reuse1 (PP5 base, T=0, 21 Dec 2026; PP5_A4NX unmeasured): five prompts of 20 to 35 tokens, each cold then twice again: at 64 every repeat reused 0 tokens; at the base's 0 each reused 18 to 34, the same text on all 30 sends, first token 0.015..0.018 s (0.037..0.055 s cold). |
| --prefix_reuse_exact | engine | 0 legacy;1 final-row repeat;2 cold-plan boundaries | 0 | Admit same-length cold-provenance prompt prefixes through repeat or cold-plan boundaries. | serve | serve: mode0 legacy on admitted placements; nonzero TP4_EXL3 only | same bits within the qualified cold recipe; target-form invariance required | G0; nonzero startup and cold-provenance gates in Interactions | Nonzero requires TP4_EXL3, ring_column_owners1, batch_thin_bits1, chunks_in_flight1, prefill_fast_plan0, prefill_chunk_rows0 and prefill_decode_rows0; multiple slots require prefill_first1 or prefill_order1/2. Namespace equality precedes numeric admission. Modes1/2 require known cold_prompt_count equal to this request length, no image and no imported snapshot. Kept tokens round down to an eight-token boundary. Mode1 additionally keeps exactly prompt_count-1 and not before decoder_from; mode2 calls the child-length cold-plan boundary helper and validates any fallback checkpoint. Ordinary reach lag is<=3968; otherwise only a valid checkpoint can reuse. Prefix_reuse0 disables reuse. Server open refuses any session_directory with exact mode1/2. No nonshrinking/growing stable1 or fork admission exists in this merged source (S main.c:935,1368; server.c:66-135,1232). | source/engine/cli/cli_options.c; Merged raw/default0 retains legacy policy. P c52ce71 modes1/2 retain16cold+160warm+14stress and separate114coldABA/xc08 checkpoint proofs; Q final06 gpq05 closes its57request BATCH coldABA, not a fresh114matrix. main 5029986 mpqa2048/mpqb1024 passes full8/256 selected records06:15:58-06:19:13; fresh S8d6bb95 qualification is separate. No automatic axis selection or original-weight-equivalence claim. Unmerged P stable1 extension evidence is confined to its branch row (R&D logs, 4-5 Nov 2026; R&D log, 5 Nov 2026 06:23). |
| --cache_scope | engine | 0 session;1 user;2 global | 0 | Choose the namespace used for tokenizer, slot and snapshot reuse. | serve | serve: all admitted placements; explicit namespace policy | same bits; service and reuse eligibility policy | G0; namespace/snapshot/idle eligibility in Interactions | 0 SESSION combines authenticated user with every recognized body/metadata/session-header identity; absent/null/empty values add no signal. UTF-8 identity strings<=512bytes each and total<=8192bytes; invalid types/limits or repeated identity headers return400. 1 USER scopes by authenticated user only; 2 GLOBAL explicitly permits cross-user/session content reuse. Anonymous requests share user "-". Namespaces gate tokenizer/KV/snapshot matching and convey neither authorization nor stored-response semantics. Snapshotv4 binds the complete namespace on the opened descriptor; old unscopedv3 files remain untouched. No session_fork or automatic same-owner cloning is parsed by S (S main.c:937; server_cache.c:180; server_sessions.c:39,150,255; server.h:42). | source/engine/cli/cli_options.c; Merged default0. Frozen Q gpq01 namespace112/112, final06 native/Responses and gpq05 cold controls pass within their epochs; the real-client gpq06 passes18Responses/17laterhits, not paired latency evidence. main 5029986 both-width references and one-slot two-user Chat/Responses smoke pass: each HTTP200/1905input/8output, equal content/reasoning, cache0 for both users. First pre-binary permission failure remains retained. Service policy orthogonal to all axes; no S axes/default change (R&D log, 5 Nov 2026 03:20,04:20,06:19,06:23). |
| --session_grace_seconds | engine | 0..3600 | 30 | Prefer retaining a recently finished namespace when choosing an idle slot. | serve | serve: all admitted placements; idle-slot policy | same bits | G0; namespace/snapshot/idle eligibility in Interactions | CLI0..3600 seconds; default30, zero disables grace. Protection is a preference, never a reservation that stalls dispatch: if all free slots are protected one is still chosen. Only idle slots qualify; explicit-session affinity breaks equal-prefix ties without bypassing namespace/content/image/reach checks (S main.c:939; server.c:137-197; server.h:50,114). | source/engine/cli/cli_options.c; Merged default30. Q namespace/affinity and merged smoke proofs are aggregate service-policy evidence; isolated latency/capacity effect unmeasured. Orthogonal to the four axes; no automatic mapping. |
| --session_save_tokens | engine | 1..1048576 | 1024 | Require this many processed tokens absent from a snapshot before saving. | serve | serve: configured eligible snapshot store on admitted placements | same bits | G0; namespace/snapshot/idle eligibility in Interactions | CLI1..1048576; default1024. API zero selects1024 but is not a CLI spelling. With a session directory, eviction/idle/shutdown saves require at least this many processed-minus-saved tokens; a continuing same-namespace prefix also checks the discarded unsaved suffix. Snapshotv4, namespace, image and engine state eligibility remain; this knob cannot enable a directory with prefix_reuse0 or exact reuse1/2 (S main.c:941; server.c:1232; server_sessions.c:407-423,616-654; server.h:111). | source/engine/cli/cli_options.c; Merged default1024. Snapshot and namespace correctness proofs do not supply an isolated performance result; no automatic axes mapping. |
| --session_load_tokens | engine | 1..1048576 | 256 | Require this much reusable-token gain before loading a snapshot. | serve | serve: configured eligible snapshot store on admitted placements | same bits | G0; namespace/snapshot/idle eligibility in Interactions | CLI1..1048576; default256. API zero selects256 but is not a CLI spelling. Select only a namespace/image-compatible valid snapshot that keeps more than the current slot and gains>=this threshold. Complete opened-file v4 header/token/namespace and engine load checks remain. Session directory requires prefix_reuse1 and exact reuse0 (S main.c:943; server.c:1232; server_sessions.c:255-286,423-445; server.h:112). | source/engine/cli/cli_options.c; Merged default256. Version/namespace/replacement correctness gates do not measure an isolated latency or throughput gain; no automatic axes mapping. |
| --shared_prefix_tokens | engine | 0..the model's context | 0 | With a --session_directory: where prompts of one cache namespace begin with the same tokens, at least this many, run that beginning once, save it, and let every other prompt load it; 0 off. | serve | with --session_directory, on splits with front steps; inert otherwise | PP5: same bits as the cold prompt's own steps; the TP splits: a prompt that loads a beginning sum order (--prefix_reuse's class) | G0; T | Follows --cache_scope: at its default nothing is shared or waited for between API users, nor between sessions that name themselves; scope1 shares among one user's sessions, scope2 among all. A prompt is compared, by tokens, with those that wait, run, lie in a slot or in the session store. The beginning runs in the cold steps of the prompt that starts it and ends at a wide chunk's end that the cold runs of the waiting prompts have too, so at least a cone and its margin (the model's, 6,381 tokens on the 1214 checkpoint) before each one's end. A later prompt for which that place is no chunk's end loads it under --prefix_reuse's class (sum order). Prompts wait for a beginning on its way only where it fits their steps; others are not held up. A slot that keeps this many tokens already goes on from those. Text only; off with --prefill_prefix_stable and exact reuse. /v1/anemone/stats counts shared_prefixes and shared_prefix_waits. | source/engine/server/server_prefix.c. 21 Dec 2026, four prompts of 22K with a 21K beginning sent together, first token median / worst against 0: PP5 (6 slots) 14.773 / 14.865 s against 19.282 / 19.369, TP4_FITQ K3 (2 slots, 512 rows) 13.049 / 15.080 against 17.774 / 19.798; texts equal; on K3 a session that loaded a beginning saved other bytes than its cold run (38,104 of 64,080 4 KiB blocks), PP5's the same. |
| --session_idle_save_seconds | engine | 1..86400 | 120 | Wait this long without work before starting an eligible idle snapshot save. | serve | serve: configured eligible snapshot store on admitted placements | same bits | G0; namespace/snapshot/idle eligibility in Interactions | CLI1..86400 seconds; default120. API zero selects120 but is not a CLI spelling. Idle saving requires store present, healthy engine, no queued or active commands and a slot meeting session_save_tokens; then saves one eligible slot at a time. Shutdown saving uses its separate drain path and does not wait this idle timer. Directory requires prefix_reuse1 and exact reuse0 (S main.c:945; server_sessions.c:616-654; server.h:113-115). | source/engine/cli/cli_options.c; Merged default120. No isolated snapshot-I/O/performance measurement or automatic axes mapping. |
| --session_file_limit_seconds | engine | 1..3600 | 10 | Give up a session's file, and the session folder until it answers again, once no byte of it moved for this long. | serve | serve: configured eligible snapshot store on admitted placements | same bits | G0 | The other sessions' tokens go on while a file moves, however slow its disk is: its disk goes on beside their steps, and the copies between the cards and 256 MiB of page-locked memory take turns with the steps, at most 40 ms each. This limit is for a disk that does not answer at all. Set it higher for a network folder, which may send a whole file only when it is closed. A load given up is a miss (the prompt is computed, the file stays), a save given up leaves its session unsaved in its slot. The server says so on stderr, saves and loads nothing more, and asks the folder with a small file after 1 s, then after twice as long each time up to 64 s; once that is through, it serves as before. At most two moves the disk still holds are kept, 256 MiB of page-locked memory and eight threads each, beside the 256 MiB of the next move and one thread of the store. | source/engine/runtime/step/step_snapshot.c, source/engine/server/server_folder.c, source/engine/server/server_sessions.c. PP5 with the original weights, two slots of 1M, 22 Dec 2026, a build whose file moves in one go against this one (before -> now), three loads each beside a stream: a file of 1.15 GB pauses the stream for at most 143.7 -> 63.9 ms, and the returning session's first token comes after 0.208 -> 0.291 s (medians); a file of 2.65 GB for at most 313.6 -> 80.2 ms (one of the three loads; the others 77.2 and 75.4), its first token after 0.401 -> 0.530 s. A larger file costs both more; none above 2.65 GB was measured. With nothing beside it a load is faster: 122.5 -> 95.8 ms (1.15 GB), 299.3 -> 228.5 ms (2.65 GB), one load each. TP4_FITQ on the K3 map (two slots, --exl3_expert_rotation=3 --wide_rows=1024), three loads each: a file of 1.13 to 1.15 GB pauses the stream for at most 189.7 -> 59.6 ms, first token after 0.267 -> 0.339 s; one of 1.77 to 1.79 GB for at most 287.8 -> 71.9 ms, first token after 0.380 -> 0.506 s; with nothing beside it a load takes as long as before. No axis maps it. |
| --driver_call_limit_seconds | engine | 0..3600 | 120 | End the server once a call of the card driver has not returned for this long; 0 never does. | serve | serve: all admitted placements | same bits | G0 | A card that hangs can hold a launch inside the driver, and with it the thread that made it and everything that waits for that thread. Where a step pipeline's threads launch the steps (--pipeline_steps above 1) the engine in most cases fails after 10 seconds or little more and ends the open answers with an error; where a prompt is being read and the lost launch keeps the card's lock, and elsewhere, and so on every BATCH server, no request then ends, with an answer or an error. A thread of the server looks at the cards' calls once a second; one that is the same at this many looks in a row ends the process with exit status 3, after a line on stderr for each card with such a call: the call, the kernel it launches, the seconds and the card's last step with its rows. Answers still open break off without an error event, and sessions not saved are lost; a service manager with Restart=on-failure starts the server again. It ends the process from the start's end (the line with the port) until SIGINT, SIGTERM or the engine's failure: a start and an end have calls that rightly take minutes; one that is open then it still counts. While the weights are loaded it only writes the line, again at each further limit, and the start goes on waiting. Looks are counted, not time, so a server that was stopped (SIGSTOP, a debugger that halts every thread) is not taken for one with a hung card; on a TP split a stop of more than about 2 seconds in the middle of a step can end in a device error, for its cards wait for each other by their own clock. Page-locking host memory is not watched. Use 0 where a debugger holds single threads or a tool such as ncu or a sanitizer makes launches take minutes. A launch into a full queue waits for the card and is no fault: a card whose steps have not moved for 10 seconds fails the engine before. | source/engine/backend/call_watch.c, source/engine/backend/cuda/backend_cuda.c, source/engine/cli/cli_serve.c. No axis maps it. |
| --session_directory_mib | engine | 1..4294967295 | 262144 | Bound one identity's snapshots in a session directory to this many MiB; beyond it the earlier ones of a session that has a longer one go first, then the least recently used. | serve | serve: configured eligible snapshot store on admitted placements | same bits | G0 | The store writes a snapshot whole, then removes others until the rest fit (the newest is kept even alone): the earlier ones of a session that has a longer one first, then the least recently used, so an identity's folder holds at most the bound plus one snapshot, the other identities' folders uncounted; a RAM file system's directory (/dev/shm) makes it the host-RAM bound of the elastic pool's spill. | source/engine/cli/cli_options.c, source/engine/server/server_sessions.c. R&D (S2, 14 Dec 2026): the spill tiers' cap (rcls RAM and disk arms). |
| --session_pool | engine | static / elastic | static | Back each session's growing pool and key tiles in granules of a fixed address range as it grows, and admit a request only where its prompt and max_new_tokens fit the free granules beside the other sessions' reserves. | generate, serve | TP splits (CUDA virtual memory); refused elsewhere | same bits | G0; T | The layout, strides, programs and graphs are the static arena's, so the kernels read the same addresses; the fit counts each arena without its growing ranges but with one session's whole context, every other slot's first step (2 x --session_pool_ahead tokens) and the pool's 256 MiB, startup prints each card's pool budget and granule ("elastic session pool:") and refuses a budget that cannot hold those. A request that does not fit takes back the least recently used idle slots' reserves (their next turn prefills again), then waits in turn; one that does not fit alone gets 503. A turn that prefills again gives the kept turn's text at T=0 but, on TP4_FITQ, not its bits at T=1 (FITQ's prefill bits follow the chunk rows); with --session_directory the reclaim saves first and the next turn loads the same bits. --exactness=exact serves one session and reclaims nothing; once it admits several, it reclaims through the session directory only, until TP4_FITQ's prefill is chunk-row invariant. | source/engine/runtime/step/step_pool.c, source/engine/backend/cuda/backend_cuda.c (card_open_elastic, arena_hold, arena_drop), source/engine/runtime/scheduler/scheduler_requests.c, source/engine/server/server.c. C1 smoke (13 Dec 2026, TP4_FITQ BATCH): 64K x 4 fits 8 static slots, 14 elastic; 1M x 4 fits 1 static, 7 elastic; T=0 shas equal static's (at 1M against the 64K control) and seeded T=1 shas at 64K x 4, MIA c4 inside noise. No axis default. Since v0.0.15 the fit keeps one whole context backable: TP4_FITQ with 1214's hybrid map (not K3 alone) at 1M opens 2 slots (static 1) over a 3,557 MiB pool on cards 1 and 3 and read a prompt of 957,307 tokens in 297.7 s (20 Dec 2026). Before, it planned first steps alone: 4 slots over 607 MiB there, and 503 for a 1,046,528-token prompt; on that 4-slot set (14 Dec 2026) one generator decoded 123.9 tok/s alone and 7.1 during a 50K cold read beside it (reader 16.1 s), against v0.0.12-beta's single 512K session's 76.7 tok/s (reader 35.1 s): a concurrent prefill starves decode there. The other TP splits at 1M, planned that way too (14 Dec 2026, against their static arms; T=0 and seeded T=1 equal on all three; MIA c4 aggregate structured / code / prose): TP4_A4NX opens 62 slots against 5 sessions and admits the 1,046,528-token prompt, but past 8 slots it keeps thin steps, 376.3 / 248.8 / 159.7 tok/s against 757.4 / 511.7 / 422.8; TP4_EXL3 (2.68 bpw) opens 25 against 2, refuses that prompt with 503, 310.7 / 215.5 / 138.2 against 438.9 / 290.6 / 239.7; TP4_PRO serves 1 against 1 with equal MIA but refuses that prompt with 503. Static on every split and axis value. |
| --session_pool_ahead | engine | 0..the model's context | 8192 | Back an elastic session's growing ranges this many tokens past its furthest step, in steps of N; 0 backs the live prefix alone (the over-read audit). | generate, serve | with --session_pool=elastic; inert otherwise | same bits | G0 | A session at t tokens holds (t / N + 2) x N tokens, capped at the context, so a step maps granules at most once in N tokens; at 0 a kernel reading past the live prefix faults on unbacked addresses. | source/engine/runtime/step/step_pool.c. R&D (C1 S1, 13 Dec 2026): unmeasured. |
| --session_pool_growth | engine | 0, 64..the model's context | 0 (off) | Reserve a request's prompt and N tokens of the elastic pool, and N more as it decodes, instead of its whole limit; where the pool runs out, pause the youngest running session in host memory and go on with it when there is room. | serve | with --session_pool=elastic; inert otherwise | same bits | G0; T | Without it a request with no max_tokens reserves the rest of the 1M context. Limits and contexts stay what they were; idle sessions are taken back before one is paused; the oldest running session always finishes (the pool backs one whole context); new requests wait while a running one waits. A paused session's growing ranges go to an anonymous memory file and back, the rest stays on the cards: nothing is computed again. | source/engine/runtime/scheduler/scheduler_pool.c, source/engine/runtime/step/step_sessions.c (step_session_page). TP4_FITQ with 1214's hybrid map (not K3 alone) at 1M, 2 slots, 20 Dec 2026: decode alone 350.5 tok/s at 0, 350.4 at 8192; four requests over two slots 310.4, 310.8 tok/s; a forced pause (pool capped at 65,536 tokens, 4 slots, N 512): 77 MB out and back in 102 ms, the stream still for 4.33 s; every text the same as alone. No axis mapping. |
| --session_host_copy | engine | 0..2 | 0 | Mode 2 also backs the first reach of every slot at open and retains those pages across resets. Both nonzero modes keep one page-locked host copy of every slot's growing ranges (its pool entries and key tiles, the slot's whole context), downloaded on the card's queue behind the steps once a session is 1,024 tokens past what the copy holds; units wholly below the session's first row of the step alone (a draft's rows may be written again), a rewind, load or clone copies again from there, and a new session in the slot from its start; under --tp_pipeline_overlap each side of the pipeline copies its own cards' ranges; refused beside a deferred mirror. A paused session (--session_pool_growth) goes out to the copy (what it lacks, the last unit too) and comes back from it, not through a memory file. | generate, serve | 1 with --session_pool=elastic, inert otherwise. 2 needs TP4_FITQ2 with an elastic pool, positive reach ahead and no test cap | same bits | held; no axis selection | R&D (H1, the live host-RAM pool, step 1): the copy that lets a paused session give its granules back without a copy and a step gather its selection from host memory. Host memory: 3,200 MiB a 1M slot with FP16 entries (calculated), page-locked at start, each identity once whatever the number of cards. | source/engine/runtime/step/step_pool.c (step_pool_host_attach, step_pool_host_queue, step_pool_host_page). h1a (21 Dec 2026, K3 map layout_k3 36127962, two FP16 slots at 1M, elastic pool), off against on: decode alone 365.7 / 318.3 / 159.9 against 365.9 / 318.1 / 159.9 tok/s (structured / code / prose), two at once 364.8 / 301.4 / 149.7 against 365.0 / 301.5 / 149.8, cold 50K first token 15.344 against 15.358 s, every text the same; about 25 GiB pinned at start in 4.8 s. h1b (K3, four sessions of 15,489 tokens in a pool of 81,408 tokens, growth 512): a pause 44.9 / 42.3 ms against 94.3 / 77.2 ms through the memory file, a resume 24.2 against 27.4 ms (pauses and resumes together 111.4 against 198.9 ms), every answer the same as alone, the resumed session's too; four slots, every card its own copy: about 50 GiB (ready 59.2 against 49.6 s). h1d (22 Dec 2026, the same setup), one copy (12.5 GiB) against a copy a card (50 GiB): the pool's attach 2.42 against 9.56 s, ready 51.9 against 57.9 s, four pauses 37.6 to 43.9 against 37.2 to 44.2 ms, resumes 24.4 and 23.7 against 24.2 and 24.3 ms, every answer the same. |
| --session_pool_tokens | engine | 0..4294967295 | 0 (none) | Test only: bound each card's elastic pool to what one session of N tokens holds there, below its free memory (a paged cache's block-count override). | generate, serve | with --session_pool=elastic; inert otherwise | same bits | G0 | Startup then asks for every slot's first step alone (one token's reach each, 2 x --session_pool_ahead), not for one whole context beside them, and refuses a cap short of that. A small cap makes the admission take back idle slots' reserves (their next turn prefills again, or loads the snapshot a --session_directory took first) and queue requests: the reclaim test's lever. | source/engine/runtime/step/step_pool.c (step_pool_cap), source/engine/cli/cli_engine_start.c. R&D (C1, 14 Dec 2026): the reclaim identity test (a reclaimed session's next turn against a never-reclaimed control, T=0 and T=1 seeded). A test lever, never a serving setting: no axis mapping. |
| --session_slots | engine | 1..1024 (SERVING_SLOTS_MOST), or max | max on serve: as many as fit, up to the split's served bound (TP4_PRO: 6 sessions and 1.5M session tokens) | Allocate this many independent active session slots; max (serve's default since 9 Nov): the most of the context (each its own --context_tokens) the cards hold, up to the split's served bound (TP4_PRO: at most 6 sessions and 1.5M session tokens in all, v0.0.9-beta; an explicit count above it is refused at startup, and so is a start whose first card keeps less than 1280 MiB free after the arenas), resolved at startup by the placement fit by bisection (printed with each card's free and budget MiB; refused, never shrunk, when not even one fits; parsing and its defaults see 8, and a max that resolves to one session takes --session_slots=1's defaults: pipeline depth, TP4_EXL3's draft policy). A knob that serves one session (--official_reference; --prefill_prefix_stable, --prefix_reuse_exact or --session_fork without --prefill_first or --prefill_order) given without --session_slots takes one session, named on stderr; with a count above 1, or max, it is refused, named. An explicit count the cards do not hold is refused before any load with the most that fit and the longest context of that count. A serve with BATCH knobs (--batch_rows) keeps at most 32 sessions open (TP4_A4NX 8), 8 of them in a step: where more decode at once, a step takes the 8 that waited longest, so a session sits out at most (sessions - 1) / 8 full steps in a row (1 of up to 16 sessions, 3 of 32); a step with a prompt's last front rows serves that prompt alone and comes on top. max is the fit's count up to that most, and a count above it is refused (original BATCH: exactly 8). A concurrency=balanced TP4_EXL3 serve runs again, before any weight loads, with concurrency=multiple's BATCH set where that set fits as many sessions as thin steps, and 2 (at max also where it fits 8, a full step: on the elastic pool, and on TP4_EXL3's and TP4_FITQ's static one from 32,768 tokens on), and then serves as many as it fits; an explicit count from 2 to that most that thin steps do not hold runs again with that set where its fit holds the count (its fallback knobs too, e.g. TP4_A4NX at 8 x 65,536 on a4nx30: thin 5, BATCH with --tp_draft_layers=0 8), else with the first rung of the split's fit ladder that holds it (TP4_EXL3: --wide_rows=1024), and only where none does is it refused, with a line naming the best fit (its sessions and route). | serve | all placements/recipes | same bits | G0 | Values above1 require serve; device draft plus THIN multiple slots requires pipeline_steps>1. Measured S10/e4c188e one1048576-token trueTHIN slot allocates with15MiB minimum CMP free: selected8/256, both2048/1024 reference pairs,15MiaAI signatures and cold9 pass; cold3795tok/s, Fraser1435.85/1443.60ms. Capacity plus short requests only, not full1Mwork/pi/peak envelope. Earlier S04 BATCH8/one-verifier slot125MiB/cold3207 retains its different recipe/source. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --queue_depth | engine | 1..64 | 64 | Bound all waiting server requests; one more is 503 with Retry-After. A waiting request holds host memory alone: its record and 4 bytes a prompt token. | serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --queue_pass_loads | engine | 0..1 | 0 | Let another named session of a user start while one loads a snapshot. Keep each explicit session in order and run one request of it at a time. | serve | all placements | same bits | G0 | Requires --cache_scope=0. A session is the full cache namespace of the user and supplied identity fields. An anonymous turn cannot pass a load. Saves and turns already granted keep their priority. | server.c waiting_head and server_test.c. |
| --queue_overtakes | engine | 0..64 | 0 | Let a waiting request pass its user's earlier ones that have twice its prompt tokens to read or more, so a short question does not wait for a long prompt to be read and answered first; each request is passed at most this many times. 0: a user's requests start in their order. | serve | all placements/recipes | same bits | held; no axis selection (it changes who waits, not a speed) | Counts only where more requests come than sessions fit. What a session slot already holds of a prompt does not count as to be read. Users still take turns. A request whose saved session is being loaded is not passed. | source/engine/server/server.c (server_waiting_joined); test: server_test. Measured (TP4_FITQ K3, one slot, T=0): four 19-token questions sent behind a 58,715-token prompt got their first token after 1.824..2.500 s instead of 19.363..20.043 s; the long prompt's moved from 18.799 to 19.958 s. On TP4_FITQ the overtaken prompt's text can move with its chunking at T=0, as with any prefill beside decode (here the 2 tokens it reused from the slot were read by a 19-token request instead of a 1,207-token one). |
| --user_queue_depth | engine | 1..64 | auto: max(1, queue_depth/2); queue_depth without --key_file | Bound waiting requests per API user. | serve | all placements/recipes | same bits | G0 | Must not exceed queue_depth; omitted becomes half global queue (at least1), or the whole of it without a key file, where every request is one user's. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --step_graphs | engine | 0..2 | 0 | Capture/replay prepared CUDA step graphs instead of eager launches; 2: also of the second form that PP5's prompt chunks take while sessions decode beside them (--core_row_blocks=2), which 1 launches kernel by kernel. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. A card whose graphs find no card memory (or fill its graph table) keeps the graphs it captured and runs its later segments eager, with the same bits; startup prints each card's free memory before and after the graphs and names such cards. The session fit counts sessions, not graphs (v0.0.9-beta). | source/engine/cli/cli_options.c; Unmeasured isolated effect. Graph memory measured 30 Nov 2026 at 1M with --session_slots=max: PP5 24-112 MiB a card (6 sessions, every graph fits); TP4_PRO about 980 MiB a CMP and 24 MiB on the PRO, every graph fits at its 1 session (at 2 sessions, which its fit no longer holds, card 0's graphs filled after 388 MiB); TP4_EXL3 on the 2.9 bpw map about 930 MiB a card, 1 session, every graph fits. |
| --engram_shared | engine | 0 or1 | 0 | Gather identical TP Engram inputs once into a shared pinned block. | generate, serve | all TP placements where shared gathers are admitted | same bits | G0; T | TP-only, immutable per-step input; no CPU expert offload. | xp04k2024-token fixture: baseline gather0/dense16 TTFT1.121s; gather1/dense16 1.111s; gather1/dense8/32/64 1.109/1.106/1.108s. Selected records identical, natural EOS after2tokens; single pass, not cold full benchmark or256-token decode proof. Prior gather A/B1.115/1.109/1.106/1.116s. Default0 retained (R&D log, 5 Nov 2026 19:36). |
| --engram_ahead | engine | 0..1 | 1 | Gather the n-gram rows of a prompt's next chunk while the chunk before it runs, once its own rows are on every card, into the same staging block. | serve | TP placements at --pipeline_steps=1 (BATCH), Engram tables in host memory; inert at a deeper pipeline, which gathers at the submit, and with step I/O | same bits | G0; T | The step compares the rows it has with those gathered and gathers again where they differ (a prompt that arrives or is cancelled, another chunk size, a decode step in between). No second staging block: about 0.9 MB of host memory at 2,048 rows. | source/engine/runtime/step/step_ahead.c; test: step_ahead_test. TP4_FITQ2 without it: the four cards idle 27 to 42 ms between two chunks of 2,048 rows (nsys, 27 Dec 2026). The same T=0 texts with 0 and 1, alone and beside other users. |
| --pipeline_steps | engine | 1..8 | 5 for PP5, PP5_A4NX and PP5_FITQ2 multi-session device THIN serving, 8 with concurrency=multiple on PP5 and PP5_A4NX; 2 for a TP serve of several slots with the device draft and no BATCH, and in the axis base of the TP4 splits without BATCH also with one slot; 1 elsewhere | Bound ordinary step pipeline depth. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Original PP5 source75 repaired pair: depth2->5 cold prefill3502->4450tok/s; Fraser C1/C4/C8 medianTTFT1475.55/6739.35/12005.55->1278.75/4308.65/7165.80ms, aggregateE2E159.306/272.776/281.481->161.620/446.244/465.998tok/s. Independent literal source/config/power/cold/lifetime and46Fraser+9fixed API identities pass. NativeV1 check_failed/exit1 are preserved; repair-aware controller/root derived proof passes. Not the separate three-genre decode sweep,1M,official equality or S10 serving result. New f52c9c5 omitted-depth5 original serve/multiple default proposal is branch-only pending candidate refs; S explicitly selects measured PP5 decode at pipeline depth 8 with 8 serving slots and raw defaults remain main39980. No original TTFT/prefill tuple is admitted by this note (R&D log, 5 Nov 2026 11:21). Integration batch applies f52c9c5; explicit depths retain their values. |
| --pipeline_order | engine | oldest / diagonal | oldest; PP5's axis base (every value but focus=decode's own order, which is the base's) diagonal | Choose which ready visit a card's pipeline worker queues first: the oldest step's, or the least diagonal's (a step's sequence plus its visit's index, the later step first on a tie). | generate, serve | ordinary PP pipelines (pipeline depth 2 or more); inert on TP4_PRO and TP4_EXL3 (one coordinator runs their flights), under --tp_pipeline_overlap and without a pipeline | same bits | G0 | diagonal lets a card the walk enters twice a step (a layout that hands rows back to an earlier card, such as focus=prefill's Z8) queue a later step's first visit while an earlier step's second waits for another card. Alone it gains nothing measurable: a hand-off then counts as sent once its copies are queued, so the later visit still queues behind the other card's work; it pays with --pipeline_arrival=front or all. | source/engine/runtime/step/step_pipeline.c. v0.0.9-beta R&D, 29 Nov 2026, PP5 at 1M with 6 serving slots, against v0.0.8-alpha's L4: R9 diagonal without the arrival gate 256K 0.91x, 1M 1.07x; with the gate (front) diagonal 1.15x / 1.34x, 4x128K 1.01x, and oldest 1.15x / 1.34x, 4x128K 1.06x: the order alone is not shown to gain, and the measured recipes (the base, focus=prefill) ran diagonal; outputs identical to v0.0.8-alpha (3 fixed Fraser T=0 inputs) on L4 and Z8. |
| --pipeline_arrival | engine | queued / front / returns / all | queued; front on the axis base of PP5, PP5_A4NX and PP5_FITQ2, all there with --focus=prefill | Count a step's hand-off between cards as sent once its copies are queued, or only once they arrived (the sender's mark passed) for a front step's hand-offs (front), for those and a decode step's to a card it visited before while another step is in flight (returns, on the decode lane too), or for every step's on the cards' main queues (all). | generate, serve | ordinary PP pipelines on the cards (the backend's mark_passed); inert on TP4_PRO and TP4_EXL3, under --tp_pipeline_overlap and without a pipeline | same bits | G0 | With the gate a card queues a front step's visit only behind work that can run at once, so its stream never holds another card's; a worker that waits for an arrival looks again every 50 us while it has work. returns is for layouts that visit a card twice a step: a decode step's second visit, queued ahead, holds the card and its worker from the other sessions' steps while its own step is on the other cards; with one user alone it stays queued ahead, and on a layout that visits every card once returns is front. all also gates decode steps: on Z8 C4 0.84x -> 0.90x and C1 0.93x -> 0.95x; on L4 and R5 the decode steps gain nothing from it. | source/engine/runtime/step/step_pipeline.c. v0.0.9-beta R&D, 29 Nov 2026, PP5 at 1M with 6 serving slots, against v0.0.8-alpha's L4 (256K / 4x128K / Fraser C1 / C4 / 1M): R9 queued 0.91x / 0.87x / 0.97x / 0.79x / 1.07x, R9 front 1.15x / 1.01x / 0.97x / 0.80x / 1.34x; Z8 front 1.17x / 1.09x / 0.93x / 0.84x / 1.40x, Z8 all 1.18x / 1.10x / 0.949x / 0.897x / 1.404x; R5 front 1.11x / 1.08x / 0.98x / 0.97x / 1.26x (R5 on v0.0.8-alpha 1.12x / 1.08x / 0.97x / 0.96x / 1.26x); L4 front within 2 % of v0.0.8-alpha. Outputs identical (3/3) everywhere. |
| --pipeline_retire | engine | drain / mark | drain; focus=prefill on PP5 mark | End a step on a card with a wait for the card behind its last task (drain), or with the slot's retire mark, the worker going on to its next ready task and the step done on the card once the mark passed (mark). | generate, serve | ordinary PP pipelines on the cards (the backend's mark_passed), pipeline depth 2 or more; inert on TP4_PRO and TP4_EXL3, under --tp_pipeline_overlap and without a pipeline | same bits | G0 | mark keeps a card's stream fed across a step's end, so its copies of the step that ended do not leave it idle; with --side_copies it is what lets the copy streams overlap the kernels. A step's slot is still taken again only once every card retired it. mark is measured as a gain only together with --side_copies=large (focus=prefill's set): without side copies it costs C4 11-14 % (L4 with the base's draft set and schedule, side copies off, against v0.0.8-alpha's release executable with that draft set in the same window: drain C1 1.005x, C4 0.968x, C6 0.992x; mark C1 1.005x, C4 0.856x, C6 0.995x; outputs identical 5/5 in both). | source/engine/runtime/step/step_pipeline.c. v0.0.9-beta R&D, 29 Nov 2026, PP5 at 1M with 6 serving slots and the draft set of the base: Z8 with the gate on every step, large side copies and mark (focus=prefill's recipe) 256K 1.22x, 4x128K 1.13x, C1 1.04x, C4 0.97x, 1M 1.60x against v0.0.8-alpha's L4, outputs identical (3/3); R5 with large side copies and mark C4 0.90x of the same window's v0.0.8-alpha L4 with that draft set, against R5 without them 0.961x: not in the base. |
| --side_copies | engine | off / large / all | off; focus=prefill on PP5 large | Copy a step's row hand-offs between cards on a download and an upload stream a card, through a device mailbox region each, so they leave the kernels' stream: off keeps every copy on the card's stream; large moves the copies of a MiB or more (a prefill step's; a decode step's stay); all moves every copy of a hand-off that has a region. | generate, serve | ordinary PP pipelines on the cards (the backend's side copies), pipeline depth 2 or more; inert on TP4_PRO and TP4_EXL3, under --tp_pipeline_overlap, with BATCH and without a pipeline | same bits | G0 | The mailboxes are allocated when the pipeline starts, after the step graphs: about one hand-off's bytes per region, a region a hand-off on each card it leaves or reaches. A card that refuses its mailbox keeps its copies on its own stream, and startup's "side copies:" line names the side-open cards. Its gain needs --pipeline_retire=mark (a wait for the card at a step's end also waits for its copy streams). | source/engine/runtime/step/step.c, source/engine/backend/cuda/backend_cuda.c. v0.0.9-beta R&D, 29 Nov 2026, PP5 at 1M with 6 serving slots, outputs identical to v0.0.8-alpha (3/3): Z8 with one copy stream a card 1M 1.40x, no gain over Z8 without; with a download and an upload stream, retirement by mark and the ticket fix (focus=prefill's recipe, the base's draft set) 1M 1.60x, 256K 1.22x, C4 0.97x against v0.0.8-alpha's L4; R5 with them C4 0.90x of the same window's v0.0.8-alpha L4 with that draft set: off in the base. |
| --tp_pipeline_overlap | engine | 0..1 | 0 | Run the CMP prefix and native PRO tail on disjoint workers. | generate, serve | original TP4_PRO, native PRO tail, pipeline depth>=2 | same bits in recorded current-recipe scope; joins unqualified | G0; T | Nonzero requires TP4_PRO, pipeline_steps>=2, no BATCH, exact numerics, native PRO, precision/reference linear and CMP-reference, FP32 wire, code_wire0 and attention_owner0. Prepared overlap topology refuses images, mirrors, backward transfers and expert pauses. Source availability does not enable an axis or qualify an untested join (S main.c:1227; step_pipeline.c:682). | source/engine/cli/cli_options.c; Merged default0. Inherited XO06 preservation and XO09 source434a895/rndo_05 gxo10/11 serving pass:12 cells and141 request/text/native-count pairs per window. TP C2-C8 improves41-47%; code C1/C2/C4/C8 serial220.75/201.47/206.24/207.30 versus overlap220.50/284.58/295.79/304.48 tok/s. Best measured PP5 remains faster at C2-C8. Prefix_reuse1 warm decode scope, not fresh S prefix_reuse0, all-step logits/state, mixed or TTFT qualification. No active S axis selects nonzero (R&D log, 5 Nov 2026 01:19). |
| --prefill_cone | engine | 0..1 | 0 | Use a bounded front region with a prepared prefill cone. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --wide_rows | engine | 0..4096 | 0 before axes, 4096 on TP4_FITQ2 with --tp_sum_card or --exactness=fast | Prepare a wide prefill program of this many rows; zero disables it. | generate, serve, capture | all placements/recipes | same bits on TP4_EXL3 at chunks above 64 rows; TP4_FITQ: the chunk's rows move prefill bits | G0 | Nonzero requires prefill_cone and >=64 rows. At 4096 rows a TP4_FITQ2 serve needs four sessions. On the 3.25 bpw map a fast serve tries 2048 rows if the automatic 4096 would cost a session or hold fewer than four. At 2048 it omits the automatic join and bit 32 of --prefill_fast_math. Overall row capacity must fit the model geometry. A start takes its split's rows from the axis row: 1,024 on PP5, PP5_A4NX and PP5_FITQ2; on TP4_FITQ2 2,048 for one user and, for several, 2,048 on the default start where the cards hold as many sessions so as at 1,024, else 1,024 (--concurrency=multiple by hand: 1,024). | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --rows | engine | 1..8; comma list, at most2 | 1 | Set ordinary THIN step row capacity (and proposal capacity minus one); a second, lower count adds a THIN program of so many rows, which the steps that it holds take. A serve with BATCH programs (--batch_rows; a TP split's default serve sets them from two sessions on) prepares no THIN program: there the second count does nothing. On a TP split a second count that is a default is left out, with a line, where a session fits only without its step graphs. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --context_tokens | engine | 1..1048576 | 1048576 (owner, 9 Nov: 1M for every session, generate's too) | Allocate the maximum prompt-plus-generation context per slot. | generate, serve | all placements/recipes | same bits | G0 | Model capacity must be positive and a multiple of16 (MODEL_CONTEXT_GRANULE; another value is refused at parse, naming the granule); TP also requires at least16384. Measured S10 trueTHIN one1048576-token slot allocates with15MiB minimum CMP free and short C1/cold/Fraser work passes (gxf_s10_single_1m_strict_s10_v1.json); not full1M work, pi, peak memory or eight1Mslots. Earlier S04 BATCH8/one-verifier125MiB is historical and separate. Capacity is an explicit raw override, not an inserted axis default. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --generated_tokens | engine | 1..4294967295 | generate64; serve4294967295 | Set the generation token ceiling; serving also accepts per-request limits. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --seed | engine | 0..4294967295 | generate0; serve random when omitted | Set sampler seed; omitted serving requests draw a seed. | generate, serve | all placements/recipes | sum order | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --reasoning_effort | engine | 0..100 | 0 | Set template reasoning effort from zero (off) through 100. | generate, serve | all placements/recipes | sum order | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --linear_profile | engine | 0 precision;1 speed | 0 | Choose precision or speed linear-product preparation. | generate, serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Selects measured slice counts; reference-order chains remain identical across slices. Isolated profile0/1 whole-workload effect unmeasured (source/engine/library/block_scaled_linear/linear.c, trunk01). |
| --linear_order | engine | 0 fixed;1 reference | 1 | Choose fixed (zero) or source reference (one) product accumulation order. | generate, serve | all placements/recipes | sum order | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --official_hc_rows | deepseek_v41_flash | parser0..8; admitted0/1/3/4/8 | 0 | Select pinned HC arithmetic with an explicit reference call shape. | generate, serve | original PP THIN only for nonzero; TP and EXL3 unsupported | sum order toward pinned-source HC; full-model identity unqualified | G0 | Parser accepts0..8; model preparation admits only0/1/3/4/8. Nonzero requires original PP THIN, actual rows1/3/4/8, no allocated draft positions, row_capacity<=8, state16, linear_profile0, linear_order1 and CMP reference. WIDE, vision, TP and EXL3 are unsupported. Static reference shape does not switch prompt8 to cached1 or establish verification invariance; conditional snapshot identity retains legacy domain0. Exact-axis composition remains held (S main.c:964; model_v41.c:186,204; model_v41_program.c:5044). | source/models/deepseek_v41_flash/options/ds41f_options.c; Merged default0 through the R HC subset in main75d3d17/S829ac34. Inherited XR04 ordinary preservation343/343 and first-attention HC1/HC8 checks retain their limited runtime scope. XR06 passes64 crossed direct/staged complete HC sites,48 fixed-F HC prefixes and corrected norm/rotation/observer gates. Not complete runtime composition, persisted logical-state, generation or speculation proof. Component CMP R1/F1 projection11.296us versus legacy5.040; stagedR8/F8 22.488us versus direct92.864/legacy12.064. No full S C1/C8 step-cost inference. Only a held exactness=exact dependency; no nonzero balanced/fast/EXL3 HC axis mapping (R&D log, 5 Nov 2026 02:46; FIXES.md:23-26). |
| --official_reference | deepseek_v41_flash | 0 / 1 | 0 | Select composed official-reference arithmetic through prepared original-weight programs. | generate, serve | original PP THIN serial M1 only | official-reference arithmetic on the recorded original PP THIN serial M1 fixtures; final-binary release receipts required | G0; nonzero requires original PP THIN, rows1, one session, context capacity at most512, no wide/full or speculative program, native PRO and HC reference rows1. Serving also requires prefix_reuse0/prefix_reuse_exact0/session_fork0. TP and EXL3 refuse. | Exact axis inserts the canonical placement and supporting flags; conflicting exact recipe overrides refuse. Balanced and omitted-axis defaults are unchanged. | XR57 production prelude and two autonomous 256-draw CLI source comparisons pass; XR59 canonical 2048/1024 hashes pass. Earlier XR50b/XR53 release components and XR48/XR49 source/state proofs retain their stated scope. Final-binary CLI/server/default and quiet-cost receipts, including final C1 cost, are maintained externally in COSTS.md/REPORT_v4.md and must pass before shipping. |
| --attention_pool_fp4 | deepseek_v41_flash | 0 / 1 | 0; exactness=fast on PP5 1 | Store each attention pool entry (the compressed key-value rows the indexer selects from) as the reference's 288-byte FP4 record: E2M1 codes of its 512 dims and an E4M3 scale per 16, rounded as the reference rounds them (official_fp4_row), in place of 1,024 bytes of FP16; the core turns each record back into FP16 exactly. The window ring stays FP16, the index keys are --index_keys_fp4's. | load, generate, serve | PP5, TP4_EXL3, TP4_A4NX, TP4_FITQ and TP4_FITQ2 (not run on cards there), the reference order (--linear_order=1) on the cards' own arithmetic; refused, named, on TP4_PRO, PP5_A4NX, PP5_FITQ2 and the TP2 splits, with --linear_order=0, --pro_emulation=1 and --official_reference=1 | lossy | G0; nonzero refused on TP4_PRO and the TP2 splits, with the fixed order, the PRO's emulation of class 80 and the official reference. | A pool takes 288 bytes an entry, so more sessions fit at a context (--session_slots=max follows the fit) and layouts that fit no 1M session before do. Session snapshots and prefix reuse keep the format apart (a pool range's bytes are in a snapshot's identity). | source/models/deepseek_v41_flash/attention/ds41f_attention_state.cu, ds41f_attention_core.cu. Rounding: equal to the reference's official_fp4_row on 42 million values (sm_80 and sm_120a, tools/models/deepseek_v41_flash/measure/fp4_rounding_check.cu). Quality, PP5 with 6 rows, the 435-case golden corpus (66,409 positions) against FP16 pools: dNLL +0.00029 (standard error 0.00050), top-1 595 gained and 581 lost, KL to the exact reference unchanged (-0.00006, standard error 0.00027): at noise. At 1M context, the next 2,048 true tokens of five documents (8,704 positions): +0.0044 nats a token (2.1 to 2.4 standard errors, about +0.4 % perplexity), most on unseen prose and code: lossy, so exactness=fast alone. Sessions of 1M on PP5, the v0.0.10 build: R5 12 (6 with FP16 pools), L4 at pipeline depth 8 12, PR 8, P12 12. Speed of each PP5 layout with the records (v0.0.10-beta): SERVING.md, this knob. The TP4 splits of a map: every rank holds each session's whole state, 1,532 MiB a card at 1M in place of 3,372. TP4_FITQ, K3 map, rotation 2, --wide_rows=1024, 1M, 20 Dec 2026: one session 331.5 / 278.1 / 133.0 tok/s (structured / code / prose), FP16 339.8 / 299.9 / 145.2; a 53,763-token prompt 16.0 s, FP16 15.6; the records hold four sessions of 1M there, FP16 one. |
| --decode_lane | deepseek_v41_flash | 0..8 | 5 on PP5's serve (its axis base) and on PP5_FITQ2's, 2 there with focus=prefill or ttft; 0 otherwise | While a prompt is read, run the decoders' thin steps on a second command queue of each card, with step areas of their own, so that a thin step passes the chunks of other sessions' prompts in place of waiting behind them. The number bounds the lane's steps in flight while a prompt's step is on the cards: more decodes faster beside a prompt and reads the prompt slower (a cold 60K prompt beside 5 users, with 2, 5: PP5 128, 222 tok/s together, its first token after 14.7, 20.4 s; PP5_FITQ2, 3.25 bpw map, 219, 258, 14.9, 18.1 s); 0 keeps every step on the cards' one queue, in order. | serve | PP5, PP5_A4NX and PP5_FITQ2, at a pipeline depth of 2 or more; TP4_FITQ's thin steps; refused, named, on the other TP splits and with --batch_rows; no effect with --official_reference=1, a serial route, and with --original_head_offload, whose flights share the CMP cards' head areas | same bits | G0 | No concurrent prompt is serialized: the prompts' chunks keep their queue and their order. A session has its steps on one queue at a time; a session's first token and its decode may be on either. A prompt is read from its first row's turn until its last row has landed, between its chunks too; without one the decoders' steps take the cards' one queue, as with 0. Adds the areas of a thin step and its graphs to each card. | source/engine/runtime/step/step_pipeline.c (step_lane_attach), source/engine/runtime/scheduler/scheduler_flights.c, source/models/deepseek_v41_flash/plan/ds41f_plan.c (ds41f_plan_lane_create); tests: prefill_interleave_test, serving_checkpoint_test. PP5, 1214, six sessions at 1M, 20 Dec 2026, T=0. Beside one cold 54K prompt, without a lane -> with 2: one decoder 9 -> 73 tok/s (largest gap 44 ms), the prompt 3,374 -> 3,781 tok/s; three decoders together 39 -> 184 tok/s (largest gap 74 ms), the prompt 3,244 -> 3,087. Two cold prompts beside three decoders advance together: 1,554 and 1,543 tok/s, first tokens after 34.7 and 34.9 s. 3 gives three decoders 244 tok/s and the prompt 2,666. Six streams, 48 prompts of 16 to 912 tokens with 200-token answers: whole run 259.4 to 261.1 -> 318.5 tok/s, all of it from the time in which new prompts are read; while all six decode, 524 either way. 30 compared texts identical. PP5_FITQ2 (pairs; SERVING.md), 0 -> 2: prose 9.9 -> 62.6 tok/s, code 25.8 -> 134.0; two of prose and one of code 45.5 -> 185.8. 0 -> 1: the three 46.2 -> 92.8, first token 11.62 -> 11.49 s. TP4_FITQ (hybrid map), where every card works on every step, before the lane's pause: one decoder 7.7 -> 15.1 tok/s, three 31.3 -> 19.5, four streams without a prompt beside them 225.7 -> 182.6 (T=0). With the pause (--prefill_decode_share beside the lane) and one prompt step in flight, K3 map, 512K x 2 sessions, expert rotation 3, 2,048 rows, one generator beside a cold 53,862-token prompt (21 Dec 2026, T=0): share 20 without a lane, the prompt's first token after 17.32 to 17.45 s, the generator 25.5 to 25.9 tok/s while it is read; the lane at share 10 17.13 s, 27.0; at 12 17.45 to 17.50 s, 30.2 to 30.4; at 15 18.08 s, 34.5; at 20 19.18 s, 40.7. Every text the same. The lane at share 12 against share 20 without it, one pass each, T=0, every text the same (21 Dec 2026): K3 map, 256K x 4 sessions with --concurrency=single (the fit ladder's rotation rung), a cold 53,862-token prompt beside one generator: the generator 25.8 -> 30.3 tok/s while it is read (largest gap 904 -> 846 ms), the prompt's first token 17.27 -> 17.40 s; beside three: 8.1, 19.3 and 8.3 -> 9.6, 24.7 and 9.5 tok/s, 17.45 -> 17.44 s; four streams over 12 prompts 186.9 -> 192.0 tok/s; one stream without a prompt beside it 182.0 -> 181.7 (each of six prompts -0.1 to -0.3 %). Hybrid map at 1M, one session (a prompt waits for the generator): one stream 178.1 -> 177.4, two 182.7 -> 182.2. TP4_FITQ's default stays 0. |
| --decode_lane_hold | deepseek_v41_flash | 0..100 | 0; 100 with focus=decode on PP5's serve; explicit values win | Let a prompt's chunk wait, before each of its long launches (the routed experts' products and the wide ones of the trunk and of the dense weights), while a step of the decode lane is on that card: at most this many percent of the time the chunk has run there since it last waited, and at most 10 ms at a time. A launch that already runs is never stopped, so without the option a decode step waits behind it. Faster decoding beside a prompt, a later first token for the prompt; 0: the chunk's launches follow one another. | serve | PP5, PP5_FITQ2 (before the FITQ 2.0 experts' products and the original's dense ones) and PP5_A4NX (before the trunk's launches and the PRO's experts alone, not the CMP cards' routed experts; not measured there); refused, named, on the TP splits; no effect without a decode lane (--decode_lane=0, or where no lane starts, which the start says) | same bits | G0 | At 100 the waits take at most half of the card's time, so a prompt always goes on; a prompt's thin last step never waits. A wait ends by the card's own clock at the latest: a decode step that fails or whose request is cancelled does not hold a prompt for longer than that. Prompts keep their chunks, their queue and their order. 16 bytes a card. | source/engine/backend/cuda/kernel_hold.cu, source/engine/backend/hold_records.h, source/models/deepseek_v41_flash/builder/ds41f_program_walk.c (visit_hold); tests: ds41f_program_test, ds41f_axes_test. PP5 R5, six sessions of 1M, checkpoint 1214, T=0, 22 Dec 2026, two runs each, 0 -> 100, means, every text the same. Beside one cold prompt of 53,863 tokens: one decoder 77.7 -> 85.1 tok/s over its whole answer and 61.3 -> 79.1 while the prompt is read, the prompt's first token 11.45 -> 12.38 s (4,703 -> 4,351 tok/s), all done after 16.77 -> 15.32 s; three decoders 67.9 -> 81.3 tok/s each over their whole answers, 13.40 -> 14.53 s, 17.12 -> 16.55 s; five 46.6 -> 56.0, 13.54 -> 14.50 s, 16.73 -> 16.52 s; six at once (twelve sessions of 512K) 37.8 -> 44.5, 13.45 -> 14.47 s, 16.74 -> 16.52 s. Largest gap between two tokens of a decoder 45 -> 38 ms with one, 74 -> 55 with three, 114 -> 87 with five, 125 -> 104 with six. With focus=decode (L4, 23 Dec 2026, one run an arm) beside the same prompt: one decoder 56.9 -> 80.3 tok/s while the prompt is read and 78.1 -> 87.5 over its whole answer, the prompt's first token 10.57 -> 11.45 s, all done after 16.68 -> 14.90 s; three 54.3 -> 76.4 each while it is read and 67.9 -> 82.8 over their whole answers, 12.30 -> 13.75 s, 16.86 -> 15.77 s; --focus=decode --decode_lane_hold=0 turns it off. Six conversations of several turns with --prefill_mixed_chunks=1 (R5, 23 Dec 2026, four runs each): 54.9 -> 70.0 tok/s, the first token of a follow-up turn 0.89 -> 1.14 s (mean), all done after 19.94 -> 19.66 s; with a prompt of 32,398 tokens among them 59.1 -> 75.7, 1.42 -> 1.77 s, 21.19 -> 21.17 s. One decoder without a prompt 108.9 -> 108.8 tok/s, one prompt without a decoder 10.02 -> 10.07 s. |
| --pair_users_from | deepseek_v41_flash | 0..32 | 7 on PP5_FITQ2's serve with 7 session slots or more and the draft on the cards; 0 otherwise | Several users who write answers at once on a pipeline: from this many of them on, a step takes two sessions (--pair_max_users: up to four), each with its proposals and a draft of its next ones, in place of one, so the cards run one step for all of them. 0 disables sharing on the main queue alone. Set both --pair_users_from=0 and --lane_pair_users_from=0 for one user a step on both queues. | serve | PP5, PP5_A4NX and PP5_FITQ2, at a pipeline depth of 2 or more with --rows of at least 4 and the draft on the cards (--speculative=2 or 3), at least 2 session slots; refused, named, on the TP splits, whose --batch_rows takes several users already; a start says why it has no effect where one of these is missing or --draft_policy=3 (adaptive) sets the depths | same bits | G0 | A pair is formed only while more sessions are ready than steps can still leave, so give the pipeline's depth + 2 or more: below that a pair would leave a card without a step. With a smaller number they begin at the depth + 1 users, which the start names. Session slots above 32 take part too. The threshold goes up to 32 users. Never while a session reads a prompt, where the steps of --decode_lane take up to --pair_max_users by --lane_pair_users_from; never with a session that has no proposal, whose one row runs in a step of its own, and always with the session in turn. Two rounds share a step only when both fit in its rows (--rows) whole; with --pair_max_users of 3 or 4 the last step that may leave cuts them to fit. Each row has the bits of a step of its own. Each session's draft is as long as in a step of its own (--draft_sampled_block); with --draft_quantized_head=1 the two run side by side and read the draft's 4-bit head once. A program more in the step graphs, which shares every card's graph but the draft's. The live record counts such steps (steps_of_two_users) and omitted proposals (proposals_left_out). | source/engine/runtime/scheduler/scheduler_flights.c (users_due), source/models/deepseek_v41_flash/builder/ds41f_program_walk.c (ds41f_pair_program_prepare); tests: engine_pair_test, step_graphs_test, ds41f_dspark_program_test. |
| --pair_max_users | deepseek_v41_flash | 2..4 | 4 on PP5_FITQ2's serve; 2 otherwise | The most users who write answers in one step of a pipeline, for --pair_users_from's steps and for --lane_pair_users_from's: with 3 or 4 a step takes a third and a fourth user where many wait, more tokens a second for all of them. | serve | PP5, PP5_A4NX and PP5_FITQ2, with --pair_users_from or --lane_pair_users_from; --rows of at least two for each user. The TP splits refuse 3 and 4 and report an explicit 2 as idle. A pipeline reports an explicit value when neither queue shares steps | same bits | G0 | A third user joins only when more users write than two for each step in flight, a fourth when more than three do, and only where the step then brings more tokens a second by the drafter's own confidence in its proposals and the measured time of such a step. With 3 or 4 a step's rounds may be cut to its rows: every user keeps at least one proposal, the proposals least likely to stand are left out, of two users' the longer round's last. With 2 a step takes two whole rounds or one. Each number of users is a program more in the step graphs, and from the third on takes 6 MiB of the card with the head (twice with a lane). The live record counts the steps by their users (steps_of_two_users, steps_of_three_users, steps_of_four_users) and the proposals left out (proposals_left_out). | source/engine/runtime/scheduler/scheduler_flights.c (users_due, pair_joins, rounds_cut), source/models/deepseek_v41_flash/builder/ds41f_program_head.c (ds41f_pair_drafts_join); tests: engine_pair_test, step_graphs_test, ds41f_dspark_program_test. |
| --pair_target_rows | deepseek_v41_flash | 8 or 16 | 8 | The most rows of a step that three or four users share. With 16 such a step may check up to 16 rows, their last tokens and the proposals behind them, in two slabs of eight, so that long rounds whose proposals are likely to stand are not cut to eight rows. | serve | PP5_FITQ2, with --pair_max_users of 3 or 4 and --pair_users_from or --lane_pair_users_from, --rows=8, the reference CMP order (--cmp_order=reference) and the head on the cards (no --original_head_offload); refused, named, elsewhere | same bits | G0 | Only the last step that may leave takes 16 rows, only while more than three users write for each step in flight (16 without a prompt, 10 beside one), and only where its rows are expected to bring 14 tokens or more and 5 % more tokens a second than the step of eight, by the drafter's own confidence and the measured time of such steps. Users who write code gain; stories and up to 12 users without a prompt keep the steps of eight. Two programs more in the step graphs, twice with a decode lane, and up to 15 MiB a card. The live record counts such steps (steps_of_two_slabs). | source/engine/runtime/scheduler/scheduler_flights.c (slabs_may_fly, shared_rate), source/models/deepseek_v41_flash/builder/ds41f_program_walk.c (slabs_head); tests: engine_pair_test, ds41f_dspark_program_test. |
| --pair_draft_top1 | deepseek_v41_flash | 0 / 1 | 0 | In a step that several users share, each row of the draft layers takes its best routed expert alone in place of three: the drafts of such a step are ready sooner, and fewer of them may stand. | serve | PP5, PP5_A4NX and PP5_FITQ2, with --pair_users_from or --lane_pair_users_from. A pipeline reports 1 when neither queue shares steps. The TP splits refuse 1 | draft-only | G0 | The target reads and checks every proposal as ever, with six experts a row, so the answers are the same. A step of one user drafts with three experts. | source/models/deepseek_v41_flash/builder/ds41f_program_experts.c (experts_per_row), source/models/deepseek_v41_flash/moe/ds41f_router.cu (router_select_draft_one); test: ds41f_dspark_program_test. |
| --lane_pair_users_from | deepseek_v41_flash | 0..32 | 5 on PP5_FITQ2's serve with a decode lane and 5 session slots or more; 0 otherwise | Several users who write answers while a prompt is read: from this many of them on, a step of the decode lane takes two sessions (--pair_max_users: up to four) in place of one, as --pair_users_from's do without a prompt. More tokens a second for the users, a later first token for the prompt, whose chunks share the cards with more rounds. 0: one session a step of the lane, always. | serve | PP5, PP5_A4NX and PP5_FITQ2, with --decode_lane of at least 1 and what --pair_users_from asks for; refused, named, on the TP splits; a start says why it has no effect where one of these is missing | same bits | G0 | The lane shares steps even above 32 session slots. It stands alone: --pair_users_from does not set it, nor it that one. A pair is formed only while more sessions are ready than steps of the lane can still leave: with a smaller number they begin at the lane's steps in flight + 1 users, which the start names. --lane_pair_steps says how many of the lane's steps are in flight meanwhile, and with it how the users and the prompt divide the cards. Each row has the bits of a step of its own. A program more in the lane's step graphs. The live record counts such steps with the others (steps_of_two_users). | source/engine/runtime/scheduler/scheduler_flights.c (users_due, lane_most_steps), source/engine/cli/cli_engine_start.c (decode_lane_failed); tests: engine_pair_test, ds41f_dspark_program_test. |
| --lane_pair_steps | deepseek_v41_flash | 0..8 | 3 on PP5_FITQ2's serve where --lane_pair_users_from is 5 by default; 0 otherwise | The decode lane's steps in flight at most while a prompt is read and so many users write that they take several (--lane_pair_users_from): a smaller number leaves the prompt more of the cards, a larger one gives the users more rounds. 0: as many as with fewer users (--decode_lane). | serve | PP5, PP5_A4NX and PP5_FITQ2; refused, named, on the TP splits; no effect without --lane_pair_users_from or above --decode_lane | same bits | G0 | With fewer users than --lane_pair_users_from the lane keeps --decode_lane's steps, so that a few users, whose steps take one each, lose nothing. A step of two costs a prompt less than two steps of one: beside a prompt the first cards of the pipeline, which read the longest part of it, are busy all the time. PP5_FITQ2, 3.25 bpw map, beside a cold 60K prompt, 3 -> 4: 5, 8, 12 and 15 users 258, 356, 387, 394 -> 255, 349, 416, 465 tok/s together, the prompt's first token 1.0, 1.9, 3.3, 4.4 s later. | source/engine/runtime/scheduler/scheduler_flights.c (lane_most_steps); tests: engine_pair_test. |
| --lane_more_steps_from | deepseek_v41_flash | 0..32 | 0 | While a prompt is read: from this many users who write answers on, the decode lane has one step more in flight than --lane_pair_steps says. More tokens a second where many users share the lane, a later first token for the prompt. 0: never. | serve | PP5, PP5_A4NX and PP5_FITQ2; refused, named, on the TP splits; no effect without --lane_pair_users_from and --lane_pair_steps, or where that is --decode_lane already | same bits | G0 | With few users one step more finds too few of them ready to be full and makes the prompt later for little; with many it is full. A smaller number than --lane_pair_users_from begins there. | source/engine/runtime/scheduler/scheduler_flights.c (lane_most_steps); tests: engine_pair_test. |
| --draft_quantized_head | deepseek_v41_flash | 0 / 1 | 1 on PP5's and PP5_FITQ2's serve and generate; 0 otherwise | Draw the draft's proposals from 4-bit copies of the target head and the draft's Markov head (16 uniform levels with a step a row, packed on the PRO at load), each draft position one launch that re-scores its 8 best candidates with the bfloat16 rows. Proposals differ now and then; the verified tokens do not. | generate, serve (capture keeps 0) | PP5 and PP5_FITQ2 with the device draft (--speculative=2 or 3); refused, named, on the TP splits | draft-only | G0 | The default on every axis value of PP5 for serve and generate (no axis set changes it); 0 is the fallback, the draft scoring with the bfloat16 heads; capture, which reads whole logits, keeps 0. The target's head, its sampler and every verified token stay the bfloat16 ones. Takes about 332 MiB on the PRO; with --draft_quantized_embedding=1 (PP5's default) six sessions of 1M fit. A session's top_p and top_k do not bound the draft's own draw. | source/models/deepseek_v41_flash/draft/ds41f_draft_head.cu, ds41f_draft_head.c; test: ds41f_draft_head_card_test. PP5 R5, 5 sessions of 1M, two round steps, T=0 (20 Dec 2026): one stream 137.6 -> 141.3 tok/s (+2.7 %), five 343.7 -> 358.4 (+4.3 %). PP5 R5, six sessions of 1M, 256 tokens a request, with --draft_quantized_embedding=1 (21 Dec 2026): one stream T=0 144.7 -> 148.7 tok/s (+2.8 %), six T=0 344.0 -> 364.1 (+5.8 %), six T=1 323.5 -> 348.7 (+7.8 %), one structured MIA prompt 233.7 -> 240.4 (+2.9 %), six 757.1 -> 830.9 (+9.7 %); 73 of 73 T=0 texts the same; the PRO's free MiB after the step graphs 1,133 -> 801; the load's state set-up +0.1 s. |
| --draft_race_percent | deepseek_v41_flash | 50..200 | 120 (100 up to v0.0.17) | At a temperature: the weight, in percent, of a proposed token's logit against the noise of the draft's draw, which is the noise the target's sampler draws with. | generate, serve | PP5 with --draft_quantized_head=1; no effect without it, on the TP splits and at temperature 0 | draft-only | G0 | The default on every axis value (no axis changes it); 100 is the fallback. Other proposals now and then; every verified token is the target's own. No memory and no time a step. | source/models/deepseek_v41_flash/draft/ds41f_draft_head.cu (draft_key); tests: ds41f_draft_head_card_test, ds41f_dspark_test. PP5 R5, six streams at T=1, 96 prompts, 256 tokens a request at most (23 Dec 2026), 100 -> 120: accepted drafts a round 2.0158 -> 2.0360 (95 %: +0.006 to +0.034), 0.7 % more tokens a round; with top_p 0.95 2.0069 -> 2.0285 (+0.008 to +0.035); 192 texts equal. 120 was chosen on these prompts, so the true gain may be a little smaller. |
| --draft_quantized_embedding | deepseek_v41_flash | 0 / 1 | 1 on PP5 and PP5_FITQ2; 0 otherwise | Keep the draft's copy of embed.weight on the PRO in int8, one code a value and a float32 scale a row (the row's largest magnitude / 127), quantized by the host as the copy goes up at load: 631.7 MiB in place of the bfloat16 copy's 1,262.5. The draft's embedding of a token is its code times its row's scale, rounded to bfloat16. Proposals differ now and then; the verified tokens do not. | load, generate, serve | PP5, PP5_FITQ2 and PP5_A4NX with the device draft (--speculative=2 or 3); refused, named, on the TP splits, whose stages copy embed.weight in bfloat16; no effect with --official_reference=1 | draft-only | G0 | The default on every axis value of PP5 (no axis set changes it); 0 is the fallback, the bfloat16 copy. PP5_A4NX takes it when given. The target's embedding on card 0 stays bfloat16. The copy's error a row: rms 0.87 % of the row's rms (median, official 1214 embed.weight), at most 3.9 %. The 630.8 MiB it frees let six sessions of 1M fit on PP5 with --draft_quantized_head=1 and --head_screen=1 (the PRO's free MiB after the step graphs: 717), which without it fit five. The load's state set-up takes about 1 s more (the host's quantization). | source/models/deepseek_v41_flash/plan/ds41f_arena.c (embedding_copy, embedding_rows_quantize), source/models/deepseek_v41_flash/hyper_connection/ds41f_hyper_connection.cu (hyper_embed); tests: ds41f_plan_test, ds41f_hyper_connection_test, ds41f_hyper_connection_card_test. PP5 R5, 5 sessions of 1M, two round steps, T=0, 256 tokens a request (21 Dec 2026, the int8 copy's values written as bfloat16): with both heads, accepted a round 3.017 -> 3.022 at one stream and 2.777 -> 2.770 at five, 148.9 -> 148.3 and 371.6 -> 374.7 tok/s; 66 of 66 texts the same. PP5 R5, six sessions of 1M, 256 tokens a request, the draft's heads in bfloat16 (21 Dec 2026): one stream T=0 144.8 -> 144.7 tok/s, six T=0 344.4 -> 344.0, six T=1 329.1 -> 323.5, one structured MIA prompt 229.5 -> 233.7, six 748.4 -> 757.1; 73 of 73 T=0 texts the same; the PRO's free MiB after the step graphs 503 -> 1,133; the load's state set-up 7.5 -> 8.4 s. |
| --head_screen | deepseek_v41_flash | 0 / 1 | 1 on PP5's and PP5_FITQ2's serve and generate with --draft_quantized_head=1, --draft_quantized_embedding=1 and the device draft (its defaults); 0 otherwise | Work out a step's tokens from a 5-bit copy of the target head with a bound on each logit's error, and from the bfloat16 rows of the tokens that can still win (some tens of 129,280, as a median), in the dense product's order of additions. | generate, serve | PP5 and PP5_FITQ2; refused, named, on the TP splits; no effect with --original_head_offload, whose head lies on the CMP cards | same bits | G0 | A step with a row bounded by top_p below 1 or by top_k, and a row of more than 16,384 candidates, take the dense product. 0 is the fallback. Takes about 415 MiB on the PRO, 332 of them shared with --draft_quantized_head: 84 MiB more than that draft alone. A start whose --session_slots the cards hold only without it, or at --session_slots=max one that holds more sessions without it, runs again with --head_screen=0 and says so. Of an answer held to a format or to its tools, the first token drawn again behind the answer's first one costs one step more. Inert with --official_reference=1; anemone capture reads whole logits: it runs without it and refuses 1, named. The bound holds what the tensor cores' own rounding can add, derived a class of card from its measured arithmetic, since NVIDIA leaves order and rounding open; another class is refused, named. v0.0.17's (off by default there) counted one rounding an instruction and was not proven; no wrong token is known. | source/models/deepseek_v41_flash/head_screen/ds41f_head_screen.cu, ds41f_head_screen.c; tests: ds41f_head_screen_card_test, ds41f_tp_session_fit_test, image_encoder_place_test, parse_refusal_test. PP5 R5, six sessions of 1M, two starts each (23 Dec 2026), without -> with: one stream T=0 147.9 and 147.6 -> 150.6 and 150.6 tok/s, T=1 142.0 and 141.9 -> 144.7 and 144.7, six at once T=0 379.2 to 383.6 -> 384.3 to 395.2, T=1 367.6 to 372.7 -> 376.1 to 380.4, six schemas 40.40 -> 39.81 ms a round; the texts the same; 6, 11, 17, 25 and 32 sessions of 1M, 512K, 256K, 128K and 64K fit either way (the PRO's free MiB behind the step graphs at 1M: 1,083 -> 999). json_object answers alone gain nothing (T=1: 26.81 -> 26.91 ms a round, 22 Dec 2026). Bench on the PRO, head and sampler, mean of all steps of six rows: greedy 815 -> 493 us, T=1 862 -> 582 us; token and logit equal in 14,400 rows. |
| --core_softmax_once | deepseek_v41_flash | 0 / 1 | 1 | Run the softmax of a prompt chunk's attention core once a row and head, in a launch of its own, and form the values from its weights with every head of the row in one block, in place of the same softmax in each of the row's four blocks of dims. | load, generate, serve | PP5, PP5_A4NX, PP5_FITQ2 and the TP splits, on the cards of class 80 (the CMP 170HX); no effect on the PRO, with --attention_pool_fp4=1, --tp_core_heads or --official_reference=1 | same bits | G0 | No axis value sets it. Chunk steps of 64 rows and more alone: PP5's with --span_core=1, a TP split's with --tp_chunk_core; decode steps keep their launches. Takes no memory: the weights go over the scores the softmax read. | source/models/deepseek_v41_flash/attention/ds41f_attention_core.cu (core_row_softmax, core_tile_values); tests: ds41f_attention_core_test, ds41f_attention_core_card_test, ds41f_program_test. One CMP 170HX, the attention core alone, 21 Dec 2026: 1,024 rows of a pooled layer 4,921 -> 2,996 us, of the window alone 1,682 -> 1,057 us, 512 pooled rows 2,485 -> 1,511 us; every value bit-equal in 22 cases. PP5 R5, six sessions of 1M, a cold prompt of 53,864 tokens to its first token (22 Dec 2026, three runs each): 11.46 s without, 10.77 s with it (4,699 -> 5,000 tok/s); TP4_FITQ on the K3 map 13.99 s without, 13.64 s with it (3,849 -> 3,949 tok/s). |
| --expert_scale_bits | deepseek_v41_flash | 4 / 8 | 8; concurrency=multiple on PP5's serve 4 | Keep the scale codes of the routed experts of the original format in 4 bits each on the cards, not 8: a matrix's codes as differences from its least one, whose spread the 1214 weights hold to 13 at most. The cards pack them behind the load, each layer's experts in place, and compare every matrix with the one the pack holds; the products read the codes back exactly. | generate, serve | PP5, PP5_A4NX and PP5_FITQ2, whose experts of the original format lie on a card; no effect on the TP splits, on EXL3 layers, on experts in host memory and with --official_reference=1 or --official_hc_rows | same bits | G0; a pack with a matrix whose codes span more than 15, or whose least lies outside 108 to 123, is refused by name once it is loaded; 8 loads it | Frees 202.5 MiB a layer of 384 experts, for sessions (--session_slots=max follows the fit). Session files and prefix reuse are the same at both values. concurrency=multiple gives 4 before the fit is known: where the sessions wanted fit at 8 too, --expert_scale_bits=8 beside it is a little faster for one stream. PP5, original 1214 weights, lease s18, 22 Dec 2026, 8 -> 4: 6 -> 8 sessions of 1M in a real start, 54 of 54 long54even prompts with the same logits, a session file of v0.0.17 loads. Speed, the same day, a quiet machine: one stream behind 99,175 tokens 106.2 -> 105.4 tok/s, behind a short prompt 113.4 -> 112.6; six streams together 333.2 -> 335.7; first token of a cold prompt of 99,162 tokens 16.00 -> 16.11 s; concurrency=multiple itself 105.8 -> 105.1, 112.2 -> 111.5, 322.1 -> 324.5 tok/s and 15.96 -> 16.07 s. | source/models/deepseek_v41_flash/plan/ds41f_packing.c, source/engine/library/block_scaled_linear/kernel_expert_scales.cu; tests: ds41f_packing_test, expert_scales_card_test, ds41f_expert_relaxed_card_test. |
| --core_row_blocks | deepseek_v41_flash | 0 / 1 / 2 / 3 / 4 | 2, on PP5_FITQ2 3 | Form the scores of a row of a prompt chunk's attention core in one block, and its values in one, in place of ten blocks and four, over spans of up to 512 rows whose scores and queries lie in the routed experts' pair arrays: 1 in every chunk, 2 by load, in the chunks that begin while fewer sessions decode than read a prompt, or none decodes, 3 as 2 with fewer launches: the softmax in the values' block, and the chunk's dense products packed and written in whole words. 4 as 3, and beside those decoders the pooled layers' spans of 64 rows with fewer launches as well: the scores of a row in two blocks in place of ten, softmax and values in one in place of four. | load, generate, serve | PP5, PP5_A4NX and PP5_FITQ2, the row form on the cards of class 80 (the CMP 170HX), the arrays on every card; TP refuses 4. On TP4_FITQ2, values 1 to 3 allow rank cores only with bit 1 of --tp_chunk_kernels. No effect with --span_core=0, --core_softmax_once=0 or --official_reference=1 | same bits | G0 | By load is the default on every axis value of PP5 (no axis changes it): a chunk that begins while at least as many sessions decode as read a prompt, at a tie too, takes the ten blocks and four, over spans of 64 rows, which leave the decoders more of the card, and runs without step graphs at --step_graphs=1 (2 gives them graphs too, except a chunk with an image row and a card whose graphs are full); the second launch lists take 6.1 MiB of host memory; with --original_head_offload=2, whose flight banks take no second lists, 2 acts as 1, 3 and 4 as 1 with fewer launches; 1 is the default of v0.0.18, 0 the fallback, ten blocks and four in every chunk. Spans of 64 rows and more; a last one of fewer, decode steps and the PRO keep their launches, and so does --attention_pool_fp4=1. Takes no memory: a chunk's scores and queries lie where the experts' pairs lie later in the layer; at 1M every card has 12 to 22 MiB more free and no start holds fewer sessions (--concurrency=multiple 30 of 256K in place of 29, not with --focus=prefill). | source/models/deepseek_v41_flash/attention/ds41f_attention_core.cu (core_row_form_scores, core_row_form_values, core_joined_softmax; 4: attention_core_span_scores_entry), builder/ds41f_program_views.c (core_span_array); tests: ds41f_attention_core_test, ds41f_attention_core_card_test, ds41f_plan_test, ds41f_program_test. PP5 R5, six sessions of 1M, a cold prompt alone to its first token (23 Dec 2026, four runs each), without -> with: 53,865 tokens 9.747 -> 9.419 s, 8,025 tokens 2.187 -> 2.134 s; the same answers. 2,093 tokens 0.734 -> 0.722 s, 116 to 871 tokens unchanged; 53,865 tokens beside a decoder 11.19 -> 10.70 s; 24 x 2,093 tokens by six users all done 13.67 -> 13.47 s. By load against 1 (23 Dec 2026, two servers each): a decoder while 53,866 tokens are read 58.8 -> 62.3 tok/s (0: 61.9), three 53.9 -> 57.6 each (0: 56.7), that prompt's first token 10.72 -> 11.19 s and 12.67 -> 13.29 s; alone 9.44 s with either; 24 x 2,093 tokens all done 12.67 -> 12.72 s, 48 x 522 9.35 -> 9.42 s. 3 against 2 on PP5_FITQ2 with the 3.25 bpw map, 16 sessions of 1M, chunks of 1,024 rows, --decode_lane=5 (kern2, 28 Dec 2026, open window, four starts each): a cold 60K alone 5,753 to 5,870 tok/s, an 8K 4,387 to 4,463, four 60K together 5,968 to 6,099; the first token of a 60K beside three users 18.38 to 18.15 s and beside five 20.13 to 19.80 s, those users 187.9 to 187.3 and 226.6 to 225.1 tok/s; the same answers. With the 2.60 bpw map it is taken over from there, not measured; on PP5 not measured, so 2. One CMP 170HX at 150 W, the attention core alone, 1,024 rows of a pooled layer (22 Dec 2026): 3,065 us in 16 spans of 64 rows, 2,153 us in 2 of 512 with it; every byte equal. |
| --expert_tile_rows | deepseek_v41_flash | 64..1024 | 256, on a TP split 512 (512 on every split up to v0.0.17) | The rows from which a prompt chunk's routed experts of the original format take the ordered tiles, up to 64 rows of an expert in one block, in place of 8 rows at a time. | load, generate, serve | PP5 and the layers a hybrid map keeps in the original format, on the cards of class 80 (the CMP 170HX) in the reference order; no effect on the PRO, on EXL3, FITQ and A4NX layers, on TP4_PRO with --numerics=exact, and with --cmp_order=relaxed where a layer admits it, whose tiles begin at 9 rows | same bits | G0 | No axis changes it; 512 gives v0.0.17's launches. A TP split keeps 512 unless the option is given: 256 is measured on PP5 alone. No memory: the router writes the tiles' table for every chunk. | source/engine/library/block_scaled_linear/expert_relaxed.c (expert_select_prepare); tests: expert_relaxed_test, ds41f_program_test, ds41f_split_overlap_program_test, ds41f_exl3_program_test, ds41f_expert_relaxed_card_test. PP5 R5, six sessions of 1M, cold prompts to their first token (23 Dec 2026, three runs each, two servers at 512 around one at 256), 512 -> 256: 2,093 tokens alone 0.743 and 0.747 -> 0.670 s, 4,051 tokens 1.270 and 1.279 -> 1.138 s; the last of six prompts of 272 tokens 0.621 and 0.622 -> 0.568 s, of 522 tokens 1.049 and 1.052 -> 0.954 s, of 2,093 tokens 2.929 and 2.951 -> 2.890 s; 272, 522, 1,033 and 7,987 tokens alone and six of 1,033 the same; every text equal. 64 gives the times of 256. |
| --index_keys_fp4 | deepseek_v41_flash | 0 / 1 | 0 | Store each index key (the 128 values an attention layer's queries are scored against to select pool entries) in 68 bytes, not 256: E2M1 codes of its 128 dims and a power of two per 32 of them, the reference's rounding of its index keys; the index queries are rounded alike. The scan turns each tile of 8 keys back into FP16 while it scores the one before. | load, generate, serve | PP5, TP4_EXL3, TP4_A4NX, TP4_FITQ and TP4_FITQ2 (not run on cards there); refused, named, on TP4_PRO, PP5_A4NX, PP5_FITQ2 and the TP2 splits, and with --official_reference=1 | lossy (changes results slightly) | G0; nonzero refused on TP4_PRO, PP5_A4NX, PP5_FITQ2 and the TP2 splits, and with the official reference. | At 1M a session's keys take 170 MiB a copy, not 640: up to 470 MiB less a session a card, so more sessions may fit (--session_slots=max follows the fit). Session files and prefix reuse keep the two formats apart. | source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu, attention/ds41f_attention_state.cu. Quality, TP4_FITQ with the K3 map, FP16 keys against keys rounded alike (an executable that stores them in FP16): the positions of the long54 set whose KL to the original weights is over 1 nat rise from 0.474 to 0.578 % (+0.104 points, 95 % interval by passage +0.015 to +0.201), its mean KL 0.048378 to 0.048438 and top-1 agreement 93.320 to 93.171 %; long54even's mean KL falls from 0.047032 to 0.046231 at the same 93.171 %. 40 look-ups in one text of 887,000 tokens: 47 of 90 figures of its records right against 38, 9 of 30 whole records against 4, 10 of 10 long keys both, too few to call either better. The 435-prompt golden corpus is no evidence here: its prompts have too few index entries. PP5 with the original weights at 1M a session (22 Dec 2026, FP16 keys against the records): --session_slots=max holds 7 sessions, not 6; one session decodes 105.3 tok/s, not 105.5, behind a prompt of 395,881 tokens and 112.3, not 112.6, behind a short one (means of three answers of 400 tokens at temperature 0); a cold prompt of 395,868 tokens has its first token after 70.62 s, not 69.74. The three answers behind the long prompt differ from those with FP16 keys, those of the short prompts do not: answers in long sessions differ. Quality on PP5 with the original weights (22 Dec 2026, teacher-forced, 6 rows a step), the records against FP16 keys, on long54even (prompts of 2,050 to 27,900 tokens, 6,853 positions) and long54 (2,049 to 27,901, 6,751): mean KL 0.0119 and 0.0124 nats, the same most likely token at 96.73 and 96.65 % of the positions, KL over 1 nat at one position in each set, another most likely token where the reference's has a probability of at least 0.90 at none, NLL 0.3255 to 0.3381 and 0.3227 to 0.3366. The reference of both sets is PP5 itself with FP16 keys, and the NLL is that of its own tokens, so every change counts against the records. For scale, TP4_FITQ's K3 map on the same prompts, positions and reference: mean KL 0.0470 and 0.0484, the same most likely token at 93.17 and 93.32 %. So the records are lossy and off by default: they are for a seventh session of 1M. |
| --index_scan_segments | deepseek_v41_flash | 0..8192 | 256 | Cut the key tiles of an index scan's rows into at most N segments, a block of the launch each, in launches of 16 rows and more on the layers that score every entry (2, 8, 14 and 20); 0 cuts one segment per 16 tiles of the context limit, 4,096 or 8,192 a group of rows at 1M, most of which hold no tile of a short prompt. | load, generate, serve | PP5, PP5_A4NX, PP5_FITQ2 and the TP splits, on the cards of class 80 (the CMP 170HX); no effect on the PRO, on the layers that read candidates, on a TP split's launches of 8 rows (--tp_index_span=0), and with --span_core=0 or --official_reference=1 | same bits | G0 | No axis value sets it. N caps every launch of 16 rows and more, a prompt chunk's and on PP5 a BATCH decode step's alike; a TP split's BATCH step scans 8 rows a launch. Smaller ones, a decode step of 8 rows, keep the context limit's count: 8 rows at a full 1M session are faster with it. A value at or above the context limit's own count changes nothing. Takes no memory. | source/models/deepseek_v41_flash/indexer/ds41f_index_scan.c (most_segments), source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu (index_scan_group); tests: ds41f_index_scan_test, ds41f_index_scan_card_test, ds41f_program_test. One CMP 170HX, the scan alone at a context limit of 1M, 64 rows a launch, with 256 against 0 (22 Dec 2026): a layer of ratio 2 at 54,000 tokens 730 -> 195 us, at 262,144 1,324 -> 849 us, at 1,048,000 3,802 -> 3,353 us; the layer of ratio 1 at 54,000 1,493 -> 370 us, at 1,048,000 7,657 -> 6,758 us; of 16, 24 and 56 rows, ratio 2, at 54,000 116 -> 50, 225 -> 77 and 646 -> 169 us, at 1,048,000 903 -> 894, 1,455 -> 1,313 and 3,293 -> 2,953 us; every score bit-equal at 4,096 (8,192) to 128 segments. PP5 R5, six sessions of 1M, a cold prompt of 53,864 tokens to its first token (22 Dec 2026, three runs each): 11.46 s with 0, 11.12 s with 256 (4,699 -> 4,844 tok/s); with --core_softmax_once=1 beside it 10.40 s (5,177 tok/s). |
| --index_span_kernels | deepseek_v41_flash | 0 / 1 | 0 (pp5, pp5_fitq2 and tp4_fitq2: 1) | Scan the index of a prompt chunk, 32 to 64 rows a launch, on layers 2, 8 and 14 by kernels made for such a launch: the rows of a group share each key's load from the card's memory, which goes on while they compute, and the selection counts and writes with fewer instructions a score; 0 the kernels that take any launch. | load, generate, serve | PP5, PP5_A4NX, PP5_FITQ2 and the TP4 splits of a map on class 80 cards (CMP 170HX); no effect on TP4_PRO, on the PRO, on launches of fewer rows (a decode step's, a chunk's last rows short of 32, --span_core=0, --tp_index_span=0), on layer 20 and the layers that read its candidates, with --index_keys_fp4=1 and with --official_reference=1 | same bits | G0 | No axis value sets it. TP4_PRO has no eligible span. Only PP5, PP5_FITQ2 and TP4_FITQ2 enable the kernels by default (500,000 tokens from empty, 28 and 29 Dec 2026: PP5_FITQ2, 3.25-bit map, 5,225 -> 5,395 tok/s, PP5 5,732 -> 5,820, TP4_FITQ2, 2.60-bit map, 5,125 -> 5,189). Takes no memory. A group of rows of several sessions is scored as with 0. | source/models/deepseek_v41_flash/indexer/ds41f_index_scan.cu (index_span_group and the index_span_* entries), source/models/deepseek_v41_flash/indexer/ds41f_index_scan.c (ds41f_index_span_kernels_prepare); tests: ds41f_index_span_card_test, ds41f_index_scan_test, ds41f_program_test, ds41f_split_overlap_program_test. One CMP, a source layer's launches for 64 rows (28 Dec 2026): behind 60,000 tokens 309 -> 235 us, 250,000 1,123 -> 782, 500,000 2,051 -> 1,448, 900,000 3,898 -> 2,634; for 32 rows behind 500,000 1,091 -> 755. |
| --span_core | deepseek_v41_flash | 0 / 1 | 1 | Run a prompt chunk's attention cores, index scans and selections over 64 rows a launch, in place of 8, and its window and pool writes over the whole chunk, so that a card's processors stay busy across the rows of a span. | load, generate, serve | PP5, PP5_A4NX and PP5_FITQ2; no effect on the TP splits, which take a chunk in one core by --tp_chunk_core, and with --official_reference=1 | same bits | G0 | The default on every axis value of PP5 (no axis set changes it); 0 is the fallback, launches of 8 rows. Takes scratch of 64 rows in place of 8: the core's scores, about 9 MiB a card that holds a layer, and the index scores, at 1M about 60 MiB more a card that holds layer 2, 8 or 14. A chunk of more than 3,969 rows keeps the 8-row cores. | source/models/deepseek_v41_flash/builder/ds41f_program_walk.c (attention_spans), source/models/deepseek_v41_flash/attention/ds41f_attention_core.cu (step_row_first); tests: ds41f_attention_core_test, ds41f_attention_core_card_test, ds41f_index_scan_test, ds41f_program_test, ds41f_plan_test. PP5 R5, 6 sessions of 1M, a cold 53,866-token prompt to its first token: 12.40 / 12.41 s with 0 -> 11.54 / 11.58 s with 1 (--dense_staged=0), 11.44 / 11.45 s with --dense_staged=16 too; same bits: golden 54, long54, long54even and 16 lengths of 1,025 to 53,865 tokens at R5 and L4 (21 Dec 2026). |
| --sampler_top_k_single | deepseek_v41_flash | 0 / 1 / 2 | 2 | Find top_k's bound, the k-th largest key, in one pass (the keys at or above the k-th largest of the threads' own largest keys, sorted) instead of a 64-pass bisection; on vocabulary shards (--tp_head_shards=1) each card's k largest keys are exchanged once instead of 64 four-rank exchanges. 2: there the nucleus of a top_p below 1 too, from one exchange of each card's largest weights instead of 33. | load, generate, serve | every GPU split: the unsharded sampler (k up to 1,024) and the TP shard sampler (k up to 256); larger k, or keys that do not fit, take the bisection; 2 is 1 on the unsharded sampler | same bits | G0 | The default on every axis value of every split (no axis set changes it); 1 leaves the nucleus to its search, 0 is the 64-pass bisection too. Only rows with temperature above 0, and 0 < top_k < vocabulary or, with 2, top_p below 1; the same cutoff key and least weight as by the passes, so the same weights, tokens and logits. A nucleus goes to the search where a card has more than 256 weights of at least (1 - top_p)/256 of the largest, or the lists hold less than top_p; DIAG_SAMPLER_NUCLEUS=1 prints how many. With --tp_head_shards=1 it adds a 66,048-byte list area (16 bytes more with DIAG_SAMPLER_NUCLEUS) and a 32-byte peer table to each rank, appended after the entry phase. | source/engine/library/sampling/kernel_sampler.cuh (sampler_top_keys), kernel_sampler.cu, kernel_sampler_shard.cu; identity: sampler_top_k_single_card_test (every card: every byte of the results and weights against the bisection; 8 logit rows: random, ties, all equal, not-a-numbers and minus infinities, signed zeros, bands that overflow from k 33, a ramp, outliers) and sampler_shard_top_k_single_card_test (the four CMPs, attached as TP4 serving attaches them: every card's answers in both forms and the ordinary sampler's alike, one card's list overflowing while the others fit; five nuclei over flat, tied, peaked and long-tailed rows). 2 against 1, TP4_FITQ on the K3 map, 22 Dec 2026 (one stream, T=1, top_p 0.95, structured/code/prose): 259.0/251.3/122.4 -> 268.8/262.6/127.8 tok/s (v0.0.17, whose drafts searched the nucleus too: 214.6/209.2/99.5), every text the same. 1 against 0, measured 7 Dec 2026 (T=1, top_k=20, seed 1234; every text the same at 0 and 1, C1 and C8 at once, each twice): decode TP4_EXL3 C1 91.1 -> 122.0 tok/s (122.2 at top_k=0), C8 221 -> 260 aggregate; TP4_A4NX C1 86.5 -> 121.8 (127.3), C8 257 -> 312; PP5 C1 67.6 -> 90.3 (89.7), C8 127 -> 237. A sampler launch at top_k=20: 1,836 -> 180 us on a CMP, 1,412 -> 90 us on the PRO, a sharded call 1,090 -> 91 us. |
| --tp_draft_top_p | deepseek_v41_flash | 0 / 1 | 0 | Let the draft's samplers on vocabulary shards find the nucleus of a top_p below 1 too, as the target's sampler does; 0: they take top_p as 1, since a draft only proposes and the target's sampler answers. | load, generate, serve | the TP splits with --tp_head_shards=1 and --tp_draft_shards=1; no effect elsewhere, at temperature 0 and at top_p 1 | draft-only | G0 | The nucleus over four cards takes one exchange a call, or 33 (--sampler_top_k_single), and a round calls the draft's sampler once a position. With 0 a proposal can lie outside the nucleus, where the target never answers: that position is refused. | source/engine/library/sampling/kernel_sampler_shard.cu; sampler_shard_top_k_single_card_test (the target's calls unchanged). TP4_FITQ on the K3 map, 22 Dec 2026 (one stream, T=1, top_p 0.95, structured/code/prose): 268.8/262.6/127.8 tok/s at 0, 261.2/260.0/119.0 at 1, every text the same. |
| --ignore_eos | engine | 0 / 1 | 0 | Continue generation through end-token draws to the requested token/context limit. | generate, serve | non-speculative THIN only | same mathematical draws; explicit stopping-policy change | G0; rejects speculation and BATCH | Immutable per engine; end-token draws remain ordinary token events. Normal default0 still stops at EOS. | Track R serial fixed-horizon source gate uses1; normal stopping has136 draws including EOS on that fixture. |
| --prompt_token_ids | engine | JSON file path | none | Read explicit prompt IDs instead of rendering chat messages or tokenizing text. | generate only | generate [OPTIONS] --prompt_token_ids=IDS_JSON TABLES WEIGHTS; one explicit pack | same input IDs; no mathematical change | JSON nonempty uint32 array; IDs below tokenizer vocabulary; at most context capacity minus1 | Replaces the MESSAGES positional argument; empty/duplicate paths, extra messages or explicit pack copies refuse. Automatic turbo replicas remain available. | Track R original serial M1 fixture; sampled recurrence uses the normal engine command. |
| --port | engine | 1..65535 | 8321 | Listen on this TCP port. | serve | all placements/recipes | same bits | G0 | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --speculative | engine | 0 off;1 lookup;2 device draft;3 hybrid | 0 | Choose off, n-gram lookup, the checkpoint's device draft or hybrid proposals. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Nonzero requires rows>1. Every TP startup requires the device draft or hybrid (2/3); off/lookup refuse there. Device/hybrid depth cannot exceed draft_block; multi-slot THIN requires pipeline_steps>1. | source/engine/cli/cli_options.c; 3 against 2, PP5_FITQ2, 3.25 map, 16 sessions of 1M, two starts each, open window, 28 Dec 2026, 2 -> 3: a file edit 222.6 -> 230.4 tok/s for one user, 792.8 -> 816.6 for four together, 890.4 -> 908.5 for eight; four users' stories 408.3 -> 402.6, four users' code 842.5 -> 838.1, other cells level; every text the same. |
| --draft_policy | engine | 0 fixed;1 cost;2 rate;3 adaptive | CLI EXL3 auto:0 for one session THIN (also a serve whose --session_slots=max resolves to one),2 for BATCH or several sessions; PP5 2 (its axis base) and PP5_FITQ2's serve 2 with --concurrency=single; TP4_PRO, and PP5_A4NX and PP5_FITQ2 with --concurrency=multiple, 0, or 1 with --focus=decode; the TP4 splits of a map 0 with --category=code; other placements1; explicit values win | Choose fixed, cost, rate or adaptive proposal-depth selection. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Controlled S06/d71cd05 binary76c98fc7 evidence: canonical head_shards1/head_stream1/draft_shards1/draft_layers0 with policy0 passes full8/256 selected-record references and15 C1 MiaAI native/text/finish checks in gxf_s06_code_single_short. Fixed0 C1 code230.959/prose158.954/structured330.108 tok/s; cold prefill3909 tok/s with cached0; Fraser C1 median/worst1379.4/1395.1 ms. Changing only policy0 to1, with the other concrete flags equal, fails the30K selected-record gate: all8 IDs agree but6 selected F32 logits differ, max about7.63e-5. Policy1 MD5ff1489cffe4194bb52fe36eef08056c9 equals the older S04gxf15 policy1 file despite that older recipe being unsharded. This controlled result does not establish a head-sharding cause; target width/form or selected-logit provenance remains under investigation. No current policy1 speed is measured, and fixed0 results do not transfer to it. Those S06 raw defaults were unchanged during that experiment. Current main39980c7 resolves omitted EXL3 policies to fixed0 or RATE2; other placements retain1. Cost1 still lacks same-bits-to-fixed-canonical balanced qualification. Source: evidence/xf_axes_numerics_v3/thin_current_30k.*; R&D logs (5 Nov 2026 04:38). Historical N gxd01c/01a code264.3/244.8 and prose162.7/168.7 tok/s retain their different joint-recipe scope, not this controlled S comparison. |
| --draft_threshold | engine | 0..1000 | 100 | Set the minimum draft confidence in thousandths. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --draft_base_us | engine | 1..1000000000 | EXL3 CLI14300; other placements/API12700 unless explicitly set | Estimate the base verification-step cost in microseconds. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Measured S06 xf11/gxf_s06_rate_control_pair versus gxf_s06_rate_priors_pair: RATE2, learn1/session0/ties0/core2 and identical MiaAI→M-arrivals→Fraser. Joint base/row prices 13000/1200 to 14300/690 microseconds, tail fixed0. Code C1/C2/C4/C8 changes +6.001/+3.526/+7.396/+0.446%; prose C2/C8 changes -6.168/-2.463%. Full selected8/256 references and141 cross-arm request/text/native-count/finish signatures agree; sampled native decode advances during long prefill in both warm repetitions. Fraser median deltas C1/C4/C8 +0.65/+4.50/+8.55 ms; worst deltas -5.70/+28.30/+7.00 ms. Warm-short maximum SSE gap 0.473578 to0.469387 s; no native-token timing claim. The historical zero-margin Fraser screen fails. The maintainer later accepted the N31 raw-default bucket under its noise interpretation; that selection does not rewrite this failure or by itself qualify a bounded S tuple. CPU builds/tests overlapped parts of these windows; no isolated causal or universal optimum claim. No cold/mixed/1M/full-logit/official qualification in this pair. Source: evidence/s06_rate_pair_review_v2.json. |
| --draft_tail_us | engine | 0..1000000000 | EXL3 CLI0; other placements/API2200 unless explicitly set | Estimate fixed tail cost in microseconds. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Tail0 is held fixed in the scoped S06 xf11 joint base/row-price pair; no isolated tail effect was measured. |
| --draft_row_us | engine | 1..1000000000 | EXL3 CLI690; other placements/API2700 unless explicitly set | Estimate each additional verification row's cost in microseconds. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Measured S06 xf11/gxf_s06_rate_control_pair versus gxf_s06_rate_priors_pair: RATE2, learn1/session0/ties0/core2 and identical MiaAI→M-arrivals→Fraser. Joint base/row prices 13000/1200 to 14300/690 microseconds, tail fixed0. Code C1/C2/C4/C8 changes +6.001/+3.526/+7.396/+0.446%; prose C2/C8 changes -6.168/-2.463%. Full selected8/256 references and141 cross-arm request/text/native-count/finish signatures agree; sampled native decode advances during long prefill in both warm repetitions. Fraser median deltas C1/C4/C8 +0.65/+4.50/+8.55 ms; worst deltas -5.70/+28.30/+7.00 ms. Warm-short maximum SSE gap 0.473578 to0.469387 s; no native-token timing claim. The historical zero-margin Fraser screen fails. The maintainer later accepted the N31 raw-default bucket under its noise interpretation; that selection does not rewrite this failure or by itself qualify a bounded S tuple. CPU builds/tests overlapped parts of these windows; no isolated causal or universal optimum claim. No cold/mixed/1M/full-logit/official qualification in this pair. Source: evidence/s06_rate_pair_review_v2.json. |
| --draft_probe_rounds | engine | 1..1048576 | 8; 3 on a serve of PP5_FITQ2 and PP4_FITQ2, but 8 there with --concurrency=single and --axes=off | Give one proposal after this many policy rounds without a device draft. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --hybrid_lookup_prior | engine | 0..1000 | 500 | Set lookup acceptance prior in thousandths. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --hybrid_lookup_min | engine | 1..16 | 3 | Use lookup in hybrid mode only from this n-gram length. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Hybrid requires <=lookup_ngram_max. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --draft_trace | engine | 0 in release; 0 or 1 in debug/thread/profile | 0 | Print per-round draft anchors and proposals for diagnostics. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | same bits | G0; T | Release accepts only 0; debug/thread/profile accept 0 or 1, with optional diagnostics compiled only when timing hooks are enabled (N c565010, S095a3eb). No axis enables it. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --draft_block | engine | 5..7 | 5 | Set the device draft block capacity. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Device/hybrid; TP allocates a block of5..7. Explicit draft_positions above the block refuses; omitted depth clamps to the block. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --draft_sampled_block | engine | 0,5..7 | 5 on PP5 (its axis base) and on PP5_FITQ2's serve with --concurrency=single; 0 otherwise | Give the requests that sample (a temperature above 0) a shorter draft block than --draft_block, in the same programs: at T>0 fewer drafts are accepted, and a round's last draft rows cost the card with the heads more than they bring. | generate, serve | PP5, PP5_A4NX and PP5_FITQ2, thin steps with the device draft (--speculative=2 or 3); the TP splits and BATCH refuse it | draft-only: the verified tokens are the target's whatever the block | G0; D | 0: --draft_block for every request. At most --draft_block. Each request keeps its block, so greedy and sampled requests run side by side with their own. | source/engine/runtime/scheduler/scheduler_flights.c draft_block_of, source/models/deepseek_v41_flash/draft/ds41f_dspark.cu verify_matches_entry. PP5, layout R5, 48 prompts of six kinds (16 to 912 tokens, up to 256 generated), T=1, two runs an arm, v0.0.14's draft (block 5, the cost policy) against block 7 with this at 5, both kinds by the rate policy: whole run, one stream 123.3 / 123.1 -> 125.2 / 125.0 tok/s, three 279.3 / 277.6 -> 280.3 / 280.4, six 319.0 / 315.8 -> 319.7 / 319.1; every text equal. Block 7 for every request lost with six streams at T=1 (266.8 / 265.0 -> 261.9 / 262.7, layout L4, 27 prompts). |
| --draft_positions | engine | 1..7 | 7; device/hybrid clamps to draft_block (default5) | Bound proposals verified per round. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Also set by speculative_depth. Device/hybrid explicit depth must not exceed draft_block; actual depth is min(value,rows-1). TP allocates draft_block5..7 independently, so proposal caps1..4 remain admitted. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --speculative_depth | engine | 1..7 | same as draft_positions | Alias of draft_positions. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Same destination as draft_positions; axis expansion treats aliases as one override key. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --lookup_ngram_max | engine | 1..16 | 4 | Set the longest lookup suffix searched. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Prepared model/driver validation remains authoritative; ignored outside the named implementation path. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --lookup_ngram_min | engine | 1..16 | 2 | Set the shortest lookup suffix searched. | generate, serve | generate/serve with corresponding drafter; all placements where admitted | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Must not exceed lookup_ngram_max. | source/engine/cli/cli_options.c; Unmeasured isolated effect. Source implementation/CLI contract only. |
| --numerics | engine | exact / relaxed / fast | exact | Choose admitted startup numerical policy. | load, generate, serve | all placements/recipes | sum order | G0 | Explicit exact refuses relaxed CMP order; relaxed/fast default to relaxed CMP order only for PP5, PP5_A4NX and PP5_FITQ2. TP placements retain reference CMP order and refuse explicit relaxed. Exact is admitted only for PP5, PP5_A4NX, PP5_FITQ2, TP4_PRO and TP4_EXL3. | source/engine/cli/cli_policy.c; the R&D pipeline notes of 5 Nov 2026. Unmeasured isolated effect. |
| --placement | engine | pp5 / tp4_pro / tp4_exl3 / tp4_a4nx / tp4_fitq / pp5_a4nx / tp4_fitq2 / pp5_fitq2 / pp4_fitq2 / tp2_pp2_pro / tp2_single_single_pro | pp5 | Choose prepared weight/state placement. | load, generate, serve | all placements/recipes | sum order; tp4_a4nx, tp4_fitq and pp5_a4nx lossy (their A4NX or FITQ maps, I8X2 decode operands), tp4_fitq2, pp5_fitq2 and pp4_fitq2 too (a FITQ 2.0 folder's codes, --fitq2_dir) | G0 | tp5 parses in policy helper but is refused by admission. The pipelines (PP5, PP5_A4NX, PP5_FITQ2 and PP4_FITQ2) permit layout; TP layouts refuse it. pp4_fitq2 (v0.0.23-beta): pp5_fitq2's pipeline over the four CMP cards alone, which it finds by itself; every default this table gives for PP5_FITQ2 is its default too, but for --fitq2_original_from (40: it has no PRO to keep original layers on) and --spread_prompt_layers, which it refuses; its layouts are its own, C40 for a folder below 3 bits a weight (10 sessions of 1M on 64 GB cards with the 2.60 one) and CW40 for a wider one (2 with the 3.25 one). Native PRO output depends on its layers. tp4_a4nx (v0.0.10-beta): tp4_exl3's engine, recipes and auto-batching on an A4NX map only (a map without A4NX matrices refused), the map's choice its opt-in (no --exl3_unrated_map), --exl3_tc_form=1 its default, --model_dir's default map a4nx.exl3map, no exact reference; golden 435 at R=6 with FP16 operands: top-1 93.89 %, NLL 0.169101, PPL 1.0996x of exact (2.9 bpw map: 96.20 %, 1.0446x). | source/engine/cli/cli_policy.c; COMPARISON_MATRIX.md recipe epochs; no isolated effect. |
| --weights | engine | original / exl3 | unset (as --placement and the pack imply) | Name the weight family. | load, generate, serve | all placements/recipes | same bits | G0 | Omitted: unchanged. Given without --placement: the family's default split (original PP5, EXL3 TP4_EXL3; printed without an axis flag, named by the axes gpu_split line with one), also for the axis tables (keyed on split and family); a value other than original or exl3 refuses as such; load keeps its own placement (an explicit PP5 included) and only takes the family's pack. An explicit --placement of the other family, a pack argument of the other kind (.exl3map or not) or a pack whose matrices are of the other family refuses, naming both. | source/engine/cli/cli_model_source.c take_model_source, source/engine/cli/cli_placement.c weights_placement_matches, source/engine/cli/cli_model_source.c pack_family_status; no isolated effect. |
| --model_dir | engine | a folder path, at most 1023 bytes | none (positional tables and pack) | Read the model from one folder. | load, generate, serve | all placements/recipes | same bits | G0 | Replaces the tables and pack arguments (generate keeps its messages file); names tokenizer.bin, original.anemone and the EXL3 map NAME.exl3map (--exl3_map, default model; with --weights=exl3 or tp4_exl3). Each name may be a link: resolved once to a regular file whose device and inode the open must match (a swap refuses). Startup prints each file's real path and device, and the pack's name and digests; identity stays the pack's. | source/engine/cli/cli_model_folder.c, source/engine/cli/cli_model_source.c model_folder_files and model_pack_opened; no isolated effect. |
| --fitq2_dir | engine | one or more folders, comma-separated, at most 8 | --model_dir's fitq2 folder | Read the routed experts from a FITQ 2.0 folder (container version 2), unmodified, beside the original weights. | load, generate, serve | tp4_fitq2 and pp5_fitq2; refused on every other placement and beside --safetensors_dir's EXL3 map | lossy (the folder's codes) | G0 | Not a measured option: no axis maps it. The first folder holds the manifest and every shard that is needed; a further one may hold any of the shards, a second place the load reads them from. The start says which layers' experts come from the folder and that everything else (attention, shared experts, embedding, head, draft, Engram tables) comes from the original pack. Refused, naming the reason: a folder of another model or container version, activation blocks other than 128 inputs, a missing or changed shard, an EXL3 map as the pack. | source/engine/cli/cli_fitq2.c, source/engine/formats/fitq/fitq2_pack.c, source/engine/formats/snapshot/overlay_pack.c. |
| --safetensors_dir | engine | a folder path | none (the pack) | Read the original weights from a published safetensors folder, unmodified, in place of original.anemone. | load, generate, serve | all placements/recipes; with an EXL3 map it serves the map's native extents | same bits | G0 | Not a measured option: no axis maps it. The tables come from --model_dir (then no original.anemone is needed) or the positional TABLES, without a PACK argument or with one EXL3 map. Without a map its Engram tables are served from RAM alone: a start whose tables do not fit is refused, named. Refused beside a second copy, and where the folder's config, names, types or shapes are not the chosen model's. The folder states no digests: the load learns each extent's as it reads and, once every extent was read, prints the header and tables digests of the pack the folder converts to. Replicas (turbo_load) are not searched. | source/engine/cli/cli_model_source.c snapshot_source_open, source/engine/formats/snapshot, source/engine/storage/io/storage_snapshot_linux.c. |
| --exl3_map | engine | a map's name in the folder: not empty, no '/', at most 247 bytes | model (model.exl3map); tp4_a4nx: a4nx (a4nx.exl3map) | Pick the EXL3 map NAME.exl3map in --model_dir's folder. | load, generate, serve | where --model_dir's pack is its EXL3 map (--weights=exl3 or --placement=tp4_exl3) | same bits | G0 | Selection, not a measured option: no axis maps it. One folder holds several maps of one model with one tokenizer.bin and one original.anemone, each NAME.exl3map with its descriptor beside its real file. Refused, naming it, without --model_dir or where the folder's pack is original.anemone; a name with '/' or too long refuses as such; the name is resolved as the folder's other files are (a link followed, device and inode kept). | source/engine/cli/cli_model_folder.c model_folder_map_file, source/engine/cli/cli_model_source.c take_model_source and folder_file_name; no effect on the arithmetic. |
| --cmp_order | engine | reference / relaxed | reference | Choose CMP trunk/expert sum order. | generate, serve | all placements/recipes | sum order | G0 | Explicit numerics=exact requires reference; omitted numerics resolves legacy relaxed CMP to relaxed policy. | source/engine/cli/cli_policy.c. Unmeasured isolated effect. |
| --temperature | engine | finite float >=0 | 0 | Set sampling temperature; zero is greedy. | generate, serve | all placements/recipes | sum order | G0 | Ordinary command/parser and runtime value gates apply, including under exactness=exact; temperature, top_p and seed are unrestricted within their ordinary ranges. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --top_p | engine | float >0 and <=1 | 1 | Set nucleus probability cutoff. | generate, serve | all placements/recipes | sum order | G0 | Ordinary command/parser and runtime value gates apply. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --bind_address | engine | numeric IPv4/IPv6 | 127.0.0.1 | Bind the server listener. | serve | all placements/recipes | same bits | G0 | Ordinary command/parser and runtime value gates apply. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --key_file | engine | path | none | Read API-user authentication records at startup. | serve | all placements/recipes | same bits | G0 | Regular, nonempty file <=1MiB with no group/other permission bits; at most64 unique users/keys, exact record format validated (server_keys.c:43..143). | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --stats_users | engine | comma list of <=64 usernames; each1..32 ASCII letters/digits/._- | all authenticated users; open stats when auth disabled | Authorize named users to access the statistics endpoint. | serve | all placements/recipes | same bits | G0 | Requires key_file; no empty names; endpoint authorization allowlist, independent of live-statistics presentation (server.c:595..600,1056..1072). | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --model | engine | a model folder of this build (deepseek_v41_flash) | the build's first model | Choose the model a run serves: its pack must hold that model. | load, generate, serve | all placements/recipes | same bits | G0 | The folder name only, no alias; a folder this build does not carry is refused at parse, and a pack of another model this build carries at its open (one line naming both). | source/engine/cli/cli_options.c (texts, the refusal); source/models/model_registry.c (model_registry_named, _default, _select); the build's list: model_list.c (tools/build/write_model_list.sh). No cost: one lookup at parse. |
| --model_alias | engine | 1..32 names separated by commas, 1..63 bytes each | none | Give the model more names, for requests on every endpoint and for /v1/models. | serve | all placements/recipes | same bits | G0 | Checked before anything is loaded: a name is UTF-8 without control characters or a space at either end, and none comes twice; the names are added and do not replace the model identity; metrics report the first, live statistics the name of each request. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --session_directory | engine | path | none | Persist eligible session snapshots in this directory (requires prefix_reuse=1). | serve | all placements/recipes | same bits | G0 | Each server keeps its sessions in <directory>/v5/<identity>/ and touches no other folder: the identity names the weights (the pack's or the EXL3 map's digest), the tokenizer and the arithmetic. Snapshots of releases up to v0.0.14 (<directory>/v4/*.snapshot) are neither loaded nor deleted. Refused when the weights' digest is not known. A digest of each file's head and tokens is checked at startup and before a load, one of its payload while it loads: a damaged file is deleted and the prompt computed. | source/engine/server/server_sessions.c, source/engine/cli/cli_run.c. Unmeasured isolated effect. |
| --draft_usage | engine | none / compact / full | compact | Choose draft statistics detail in responses. | serve | all placements/recipes | same bits | G0 | Ordinary command/parser and runtime value gates apply. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --dsml_parsing | engine | tolerant / reference | tolerant | Read the model's tool-call markup by the tolerant grammar, or by the v0.0.5 reference rule alone. | serve | all placements/recipes | same bits | G0 | Output parsing only: generation, sampling and every token are unchanged. tolerant (every axis value, every split) reads any spacing, bar, case, keyword alias, quoting, attribute order and left-out closing (at the end token; at a request limit a cut invoke is text, never a call), the reference's own reading first, and resolves names against the declared tools; reference is v0.0.5-alpha's exact rule (audits, golden parity). Repairs count in anemone_dsml_repairs_total; no axis inserts reference. | the model's prompt unit (its contract); the reader's tests among the model's prompt tests, tools/models/deepseek_v41_flash/tool_calls/. Parsing runs on the HTTP poller; no cost measured. |
| --dump_draft_ring | engine | path | none | Write diagnostic draft-ring rows at shutdown. | generate | all placements/recipes | same bits | G0 | Ordinary command/parser and runtime value gates apply. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --capture_golden | engine | dataset root path | none | The golden dataset root (ROOT/cases/<set>/<id>/: prompt_ids.json, token_ids.json, metadata.json), read only; ROOT/MANIFEST.json's SHA-256 (null when absent) joins the plan digest. | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (output only; generate's and serve's paths unchanged) | required with capture; a nonempty path; once | Each case is read and checked before the first card: schema_version 1, temperature 0, autoregressive_greedy, generated_positions, hashes of the canonical IDs, the model's vocabulary, the case within --context_tokens. | B3 (16 Nov 2026): source/engine/cli/cli_golden_capture.c, tests/engine/cli/cli_golden_capture_test.c and parse_refusal_test.c; no isolated cost measured (capture only). |
| --capture_cases | engine | text file path | none | The keys to capture, one set/id a line, in run order: tools/models/deepseek_v41_flash/golden/selections/release54.txt (the release's 54), or tools/golden/golden_cases.py ROOT (all). | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (output only) | required with capture; a nonempty path; once; each key set/id of [A-Za-z0-9_.-] | The keys file's SHA-256 joins the plan digest. | B3 (16 Nov 2026): source/engine/cli/cli_golden_capture.c, tests/engine/cli/cli_golden_capture_test.c and parse_refusal_test.c; no isolated cost measured (capture only). |
| --capture_out | engine | folder path | none | The capture root: OUT/cases/<set>/<id>/ in the scorer's candidate layout (tools/golden_score.md) with logits.f32 the head's F32 rows the sampler read, witness.json, CAPTURE_MANIFEST.json and cases.jsonl. | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (output only) | required with capture; a nonempty path; once; new, or a capture of the same plan; free space at least the remaining rows' bytes and 1 GiB | Resume: a case with its folder and its cases.jsonl line is skipped, a .partial folder is run again; a folder holding anything else, or another plan's capture, is refused. | B3 (16 Nov 2026): source/engine/cli/cli_golden_capture.c, tests/engine/cli/cli_golden_capture_test.c and parse_refusal_test.c; no isolated cost measured (capture only). |
| --capture_rows | engine | 1..8 | speculative_depth + 1 (1 without speculation) | The drawing rows of a forced step: 1, one row a step; 2 to speculative_depth + 1, the verify form whose rows carry the next golden tokens as accepted proposals (TP4_EXL3's head arithmetic depends on the step's rows). | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | the rows' own head arithmetic: recorded in metadata.json (rows) | 1 to 8; at most speculative_depth + 1; once | B3 ruling 2: TP4_EXL3's quality number is R = 6, with R = 1 recorded beside it. | B3 (16 Nov 2026): source/engine/cli/cli_golden_capture.c, tests/engine/cli/cli_golden_capture_test.c and parse_refusal_test.c; no isolated cost measured (capture only). |
| --capture_positions | engine | 1..4294967294 | all | The first N positions of each case (pilots); metadata.json says truncated, and golden_capture_score.py refuses a truncated capture. | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (fewer rows) | 1 or more; once | The continuation hash and token_ids.json cover the positions kept. | B3 (16 Nov 2026): source/engine/cli/cli_golden_capture.c, tests/engine/cli/cli_golden_capture_test.c and parse_refusal_test.c; no isolated cost measured (capture only). |
| --capture_free | engine | 0 or 1 | 0 | After each forced case, one ordinary T=0 command of its prompt on generate's path, its limit the positions: free_token_ids.json and free_logits.json (its events' tokens and logit bits). | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (one more command a case) | 0 or 1; once | B3 ruling 5: the pilot, and TP4_EXL3 2.9 at R = 6 on the 54; the scorer reports its first divergence. | B3 (16 Nov 2026): source/engine/cli/cli_golden_capture.c, tests/engine/cli/cli_golden_capture_test.c and parse_refusal_test.c; no isolated cost measured (capture only). |
| --capture_store | engine | logits, scores or topk64 | logits | What each case keeps. logits: logits.f32, the head's F32 rows. topk64: topk64.bin in golden_score.py's compact layout (each position's top 64 tokens and log probabilities, logsumexp, the scored token's log probability, the top-1 margin, the tail), reduced on the cards that hold the head's parts and combined in double on the host. scores: scores.bin, each position's KL against --capture_reference's compact row (its top 64 and tail bucket), the scored token's NLL, logsumexp and both top 1s, with kl_sum, nll_sum and top1_equal in cases.jsonl. topk64 and scores write no logits. | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT [--capture_store=scores --capture_reference=REF] TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (output only: the cards reduce the landed rows after the step) | logits, scores or topk64; once; scores with --capture_reference and --capture_rows below the thin program's rows, --rows (the scorer's input goes to a row the step did not land) | metadata.json names the store and holds its file's SHA-256 (logits_sha256 null). | FITQ dev-set scoring (7 Dec 2026): source/engine/library/sampling/kernel_capture_score.cu, source/engine/cli/cli_capture_score.c and cli_golden_capture.c, tests/engine/cli/cli_capture_score_test.c, cli_golden_capture_test.c, parse_refusal_test.c and tests/engine/library/sampling/capture_score_card_test.c; positions per second measured in the golden 435 validation run. |
| --capture_reference | engine | folder path | none | The compact reference the scores are taken against: REF/cases/<set>/<id>/topk64.bin (a topk64 capture's, or golden_score.py's), read and checked as read_compact checks it, with prompt_ids.json and token_ids.json the case's. | capture only | capture [generate's options and axis flags] --capture_golden=ROOT --capture_cases=KEYS --capture_out=OUT [--capture_store=scores --capture_reference=REF] TABLES PACK, or --model_dir=FOLDER; every split and map generate takes, one session | same bits (output only) | with --capture_store=scores only; a nonempty path; once; each case's topk64.bin of all its positions before the first card | Its SHA-256 in each case's metadata.json and cases.jsonl line (reference_sha256). | FITQ dev-set scoring (7 Dec 2026): source/engine/library/sampling/kernel_capture_score.cu, source/engine/cli/cli_capture_score.c and cli_golden_capture.c, tests/engine/cli/cli_capture_score_test.c, cli_golden_capture_test.c, parse_refusal_test.c and tests/engine/library/sampling/capture_score_card_test.c; positions per second measured in the golden 435 validation run. |
| --layout | engine | <=4096-byte statements joined by semicolon+space: <units>: card <c> or experts kept: <units>: <n> | automatic fill | Override the pipeline splits' (PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2) unit placement. | load, generate, serve | all placements/recipes | sum order | G0 | PP5, PP5_A4NX, PP5_FITQ2 and PP4_FITQ2 only. Units are embedding/vision/head/draft head or layers a..b, c (up to16 ranges/statement); exact spaces required. Each stage must be assigned once, ranges must exist in order, card indices and kept counts must fit, and card budgets may not be exceeded (placement.h:16..35). | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --live_stats_format | engine | text / json / table | text | Choose live server statistics format. | serve | all placements/recipes | same bits | G0 | Ordinary command/parser and runtime value gates apply. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. |
| --draft_calibration | engine | path to <4096-byte file; exactly112 integers0..1000 | none | Override draft acceptance priors in mode/position/bin order. | generate, serve | all placements/recipes | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Exactly112 whitespace-separated unsigned integers0..1000, optional trailing whitespace, no extra tokens, at most4095 bytes. Overrides acceptance priors only; cost knobs are independent (cli_options.c draft_calibration_read). | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Draft policy/calibration target-bit qualification follows gate D and the controlled S06 policy finding. |
| --draft | engine | lookup / dspark / hybrid | off | Select speculative proposal source by name. | generate, serve | all placements/recipes | draft-only with target-bit invariance across verification widths/forms; conditional sum order otherwise | G0; D | Draft aliases must agree with explicit speculative; layout only PP5; no secrets printed. | source/engine/cli/cli_options.c custom parser and named implementation gates. Unmeasured isolated effect. Draft policy/calibration target-bit qualification follows gate D and the controlled S06 policy finding. |
| --axes | engine | off | unset: the split's all-balanced row (its base) | Stage 3: off keeps the raw engine defaults with nothing inserted, the no-axis behaviour before the base recipes; gates and references pin it. | load, generate, serve | every placement | raw defaults | G0 | Refuses with any axis flag or any value but off; the resolver removes it before the parser. | Stage-3 decision 1, 8 Nov (source/engine/cli/cli_axes.c axes_off_expand); no output change against the no-axis command before stage 3. |
| --category | engine | code / prose / structured / vision / balanced | unset: balanced (an empty set on every split) | Choose the workload objective; EXL3 balanced requires its scoped mixed-user benchmark; on the TP4 splits of a map, code adds the fixed draft depth and leaves BATCH without step prices (not measured on TP4_FITQ2, whose menu of programs is its own). The measured TP4_PRO single-user decode recipe is GPU split TP4_PRO's concurrency=single set. | generate, serve | GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own (help axes lists them): --placement picks the split and no tuple changes it; balanced/fast overrides win and exact recipe conflicts refuse | axis-dependent; see help axes | No axes: CLI unchanged. A value the split's table holds refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative. | Explicit low-level knobs and existing aliases override inserted balanced/fast settings in either order; conflicting exact recipe overrides refuse. Duplicate axis selection refuses. No named presets or axis aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table; under exact an unset concurrency takes the reference recipe's single session. Omitted temperature is 0 and top_p is 1; axes leave both defaults unchanged. Within the admitted original exact scope, temperature/top_p affect sampling without changing the reference-arithmetic logits; token identity requires T=0 or matching RNG and sampler order. Our RNG/order do not match the reference; stochastic token identity is unqualified. | tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; the model's options test. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. |
| --exactness | engine | exact / balanced / fast | unset: balanced (an empty set on every split) | Choose reference arithmetic, current reproducible arithmetic, or qualified bounded-loss arithmetic. | generate, serve, capture | GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own (help axes lists them): --placement picks the split and no tuple changes it; balanced/fast overrides win and exact recipe conflicts refuse | axis-dependent; see help axes | No axes: CLI unchanged. A value the split's table holds refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative. | TP4_FITQ2 fast gives --wide_rows=4096, --prefill_join_tail=3 and --prefill_fast_math=61 with --tp_sum_card or 49 without it. A smaller width omits the join and bit 32. Explicit low-level knobs and existing aliases override inserted balanced/fast settings in either order; conflicting exact recipe overrides refuse. Duplicate axis selection refuses. No named presets or axis aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table; under exact an unset concurrency takes the reference recipe's single session. Omitted temperature is 0 and top_p is 1; axes leave both defaults unchanged. Within the admitted original exact scope, temperature/top_p affect sampling without changing the reference-arithmetic logits; token identity requires T=0 or matching RNG and sampler order. Our RNG/order do not match the reference; stochastic token identity is unqualified. | tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; the model's options test. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. |
| --concurrency | engine | single / multiple / balanced | multiple with --tp_sum_card outside capture, otherwise balanced | Choose a C1 recipe, a C2-C8 recipe, or a measured compromise. | generate, serve, capture | GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own (help axes lists them): --placement picks the split and no tuple changes it; balanced/fast overrides win and exact recipe conflicts refuse | axis-dependent; see help axes | No axes: CLI unchanged. A value the split's table holds refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative. | Explicit low-level knobs and existing aliases override inserted balanced/fast settings in either order; conflicting exact recipe overrides refuse. Duplicate axis selection refuses. No named presets or axis aliases exist. On TP4_FITQ2 with the 3.25 bpw map and concurrency unset, a tie at one session at 2048 rows takes multiple. Give --concurrency=balanced for the old thin start. On PP5_FITQ2 single gives a serve plain PP5's draft (--draft_policy=2 with its prices, --draft_block=7, --draft_round_steps=2): one user writes 122.8 tok/s in place of 105.9 with stories and 240.3 in place of 227.8 with code (3.25 bpw map, 16 sessions at 1M, 28 Dec 2026, two starts); 12 and 16 users would lose 1.1 to 2.3 %. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table; under exact an unset concurrency takes the reference recipe's single session. Omitted temperature is 0 and top_p is 1; axes leave both defaults unchanged. Within the admitted original exact scope, temperature/top_p affect sampling without changing the reference-arithmetic logits; token identity requires T=0 or matching RNG and sampler order. Our RNG/order do not match the reference; stochastic token identity is unqualified. Capture refuses multiple. | tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; the model's options test. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. |
| --focus | engine | balanced / ttft / decode / prefill | unset: balanced (an empty set on every split) | Choose the optimization objective within the selected numerical tier. | generate, serve | GPU split tables pp5 (default), pp5_a4nx, tp4_pro, tp4_exl3, tp4_a4nx and tp4_fitq; pp5_fitq2 runs pp5_a4nx's and tp4_fitq2 tp4_fitq's, each with words of its own (help axes lists them): --placement picks the split and no tuple changes it; balanced/fast overrides win and exact recipe conflicts refuse | axis-dependent; see help axes | No axes: CLI unchanged. A value the split's table holds refuses with its reason, and a split without a table refuses any axis flag; ordinary startup/model gates remain authoritative. | Explicit low-level knobs and existing aliases override inserted balanced/fast settings in either order; conflicting exact recipe overrides refuse. Duplicate axis selection refuses. No named presets or axis aliases exist. An unset axis takes balanced, so a partial tuple resolves to that row of the split's table; under exact an unset concurrency takes the reference recipe's single session. Omitted temperature is 0 and top_p is 1; axes leave both defaults unchanged. Within the admitted original exact scope, temperature/top_p affect sampling without changing the reference-arithmetic logits; token identity requires T=0 or matching RNG and sampler order. Our RNG/order do not match the reference; stochastic token identity is unqualified. | tools/cli/axes.json -> generated/engine/cli/cli_axes.inc / tools/cli/AXES.md; cli_axes.c; the model's options test. S04 gxf11/gxf12 and completed S05 gxf_s05_default1024 are scoped measurements. Corrected S06 THIN/numerical and S07 original windows have separate pending gates; each strategy identifies its source epoch. |
| --host | engine | numeric IPv4/IPv6 | 127.0.0.1 | Connect to a statistics server. | stats | all placements/recipes | same bits | G0; stats numeric host/port required; duplicates refuse | Stats command contract only. | source/engine/cli/cli_stats_client.c and server.c stats key reader. Unmeasured performance effect. |
| --port | engine | 1..65535 | required | Choose statistics server port. | stats | all placements/recipes | same bits | G0; stats numeric host/port required; duplicates refuse | Stats command contract only. | source/engine/cli/cli_stats_client.c and server.c stats key reader. Unmeasured performance effect. |
| --key_file | engine | path | none | Read a statistics API key without exposing it. | stats | all placements/recipes | same bits | G0; stats numeric host/port required; duplicates refuse | Single-key file:16..4096 ASCII letters/digits/-._~+/=, optional final CR/LF; regular file with no group/other permissions. Multi-record/commented serve key files refuse (server.c:961..995). | source/engine/cli/cli_stats_client.c and server.c stats key reader. Unmeasured performance effect. |
| --interval_ms | engine | 100..60000 | 1000 | Poll counters at this interval. | stats | all placements/recipes | same bits | G0; stats numeric host/port required; duplicates refuse | Stats command contract only. | source/engine/cli/cli_stats_client.c and server.c stats key reader. Unmeasured performance effect. |
| --format | engine | text / json / table | text | Choose statistics presentation. | stats | all placements/recipes | same bits | G0; stats numeric host/port required; duplicates refuse | Stats command contract only. | source/engine/cli/cli_stats_client.c and server.c stats key reader. Unmeasured performance effect. |
| --once | engine | flag without value | false | Print one statistics response and exit. | stats | all placements/recipes | same bits | G0; stats numeric host/port required; duplicates refuse | Stats command contract only. | source/engine/cli/cli_stats_client.c and server.c stats key reader. Unmeasured performance effect. |
| --user | engine | 1..32 ASCII letters/digits/dot/underscore/hyphen | required | Choose the user for key generation. | keygen | all placements/recipes | same bits | exactly one --user argument | None beyond command contract. | source/engine/server/server_keys.c:230. Unmeasured; no model computation. |
| --parts | engine | all / weights / engrams | all | Select the whole pack, everything except n-gram rows, or only rows and the index. | replicas list, create, verify, delete | local storage | same bits | Engrams require a pack with rows or a folder with its own supported packed tables. | Completing a complementary part makes a whole copy. Removing one part keeps the other. | tests/engine/storage/replicas/replica_manage_test.c |
| --drives | engine | auto / MOUNT[,MOUNT...] | auto | Limit the operation to these mount points. | replicas list, create, verify, delete | local storage | same bits | Only eligible drives in the search. | Use exact mount points. Directories under them are chosen by the search. | tests/engine/storage/replicas/replica_manage_test.c |
| --copies | engine | 1..64 | every eligible drive | Limit how many drives receive new data per model. | replicas create | local storage | same bits | A copy already holding the part does not count. | Internal drives first, then most space free. | tests/engine/storage/replicas/replica_manage_test.c |
| --json | engine | 0 / 1 | 0 | Print the inventory as one JSON array. | replicas list | local storage | same bits | Read only. | Includes drive and source rows. | tests/engine/storage/replicas/replica_manage_test.c |
| --stale | engine | 0 / 1 | 0 | Restrict deletion to copies whose source is gone or changed. | replicas delete | local storage | same bits | A digest selects a copy after the source disappears. | Combine with --parts or --drives. | tests/engine/storage/replicas/replica_manage_test.c |
| --all_models | engine | 1 | unset | Select copies across models. | replicas delete | local storage | same bits | Refused together with MODEL. | Still a dry run unless --yes=1. | tests/engine/storage/replicas/replica_manage_test.c |
| --yes | engine | 0 / 1 | 0 | Apply the deletion plan. | replicas delete | local storage | same bits | Requires MODEL or --all_models=1. | Leave off to see the plan and repeat command. Dry runs exit 2. | tests/engine/storage/replicas/replica_manage_test.c |
| --rate_mib | engine | 0..UINT32_MAX for replicas create, overflow-safe UINT64 bound for replicate | 0 for replicas create, 2048 for replicate | Throttle replica copy rate in MiB/s; zero is unlimited. | replicate, replicas create | all placements/recipes | same bits | source pack must open; target capacity/receipt/device gates | The replicate command takes the last value. The replicas command refuses duplicates. | source/engine/storage/replicas/replicas.c:488, source/engine/storage/replicas/replicas.h. Unmeasured isolated effect. |
| --floor_gib | engine | 0..UINT64_MAX/1073741824 | 100 | Keep this much free space on replica volumes. | replicate | all placements/recipes | same bits | source pack must open; target capacity/receipt/device gates | Parser accepts repeated replica options with last value; source/target are positional. | source/engine/storage/replicas/replicas.c:488, source/engine/storage/replicas/replicas.h. Unmeasured isolated effect. |
| --prune | engine | 0 or1 | 0 | Remove receipted older-source replicas before copying. | replicate | all placements/recipes | same bits | source pack must open; target capacity/receipt/device gates | Parser accepts repeated replica options with last value; source/target are positional. | source/engine/storage/replicas/replicas.c:488, source/engine/storage/replicas/replicas.h. Unmeasured isolated effect. |
| --adopt | engine | COPY (a path) | unset | Adopt an existing full copy of SOURCE as a replica without copying a byte: read and checked in full against the pack's digests (the file unchanged while read), then hard-linked into its drive's replica directory and receipted; a differing extent is named and gets no receipt. | replicate | all placements/recipes | same bits | source pack must open; the copy an owned regular file of the source's size, not the source, on another admitted drive | Takes one SOURCE and no DIRECTORY; --replica_external applies. Its directory is the first of the search's on that drive that exists, else one made: $HOME/anemone_engram_rnd/replicas on HOME's filesystem, then <mount>/anemone_engram_rnd/replicas and <mount>/anemone/replicas. | source/engine/storage/replicas/replicas.c (replicas_adopt), source/engine/storage/replicas/replicas.h, tests/engine/storage/replicas/replica_adopt_test.c. The check reads the whole copy: disk-timed. |
| --stage | engine | copy / load / engram | unset (the copy, then the load stage, then the Engram stage) | Run one autotune stage alone: copy prepares and verifies the replicas with their receipts and writes no profile; load tunes the TP host arena's read and writes the profile's load section as a candidate; engram tunes serving's step I/O and writes the profile's engram section as a candidate. | autotune | all placements/recipes | same bits | another stage is refused by name (copy, load and engram) | Each stage has its own options, state and profile section: the copy stage refuses --tokens and --retune, the load stage the copy stage's options and the Engram stage's, the Engram stage the copy and load stages'. Without --stage a stage whose section names this pack and these copies is skipped unless --retune, and the Engram stage is skipped without --tokens, each with one line; the combined tuning is retired (v0.0.4). | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli, stages_after_copy), source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.c (storage_autotune_engram_cli); docs/user/STORAGE_PROFILE.md. No model computation. |
| --tokens | engine | FILE of little-endian uint32 token ids | required with --stage=engram; without --stage the Engram stage is skipped, one line naming it | One real prompt as little-endian uint32 token ids (a case a file) that the Engram stage replays at its seven levels through serving's step I/O; repeat for up to 16 files, at most 1 MiB together. | autotune --stage=engram, autotune (no stage) | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; ids of this pack's vocabulary | tools/models/deepseek_v41_flash/measure/engram_trace tokenize makes them from public prompts (the golden dataset's, Hugging Face anoane/anemone-ds41f1017-golden); the profile records their digest, cases, tokens and rows, never a token. --stage=copy and --stage=load refuse it. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli), source/engine/engram/engram_autotune.c (autotune_engram_trace_open); docs/user/STORAGE_PROFILE.md. Tunes the step I/O only; no output changes. |
| --prompt | engine | refused | none (retired with the combined tuning in v0.0.4) | The combined tuning's prompt length; refused by name, as the Engram stage replays every --tokens case whole. | autotune (no stage, --stage=copy, --stage=load, --stage=engram) | all placements/recipes | same bits | refused by name by every stage, with the same reason | None. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli), source/engine/storage/autotune/storage_autotune_load.c, source/engine/engram/engram_autotune.c; docs/user/STORAGE_PROFILE.md. |
| --retune | engine | flag without value | false | Run the load and Engram stages even when their sections name this pack and these copies; each writes its section again as a candidate. | autotune (no stage) | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; --stage=copy refuses it by name | Without it a stage whose section is current (a candidate or qualified) is skipped, one line naming it; the Engram stage still needs --tokens. A --retune run is a series until a run of it ends with an exit other than 75: <profile>.retune-series names each stage that finished in it, so the same command repeated after exit 75 skips a finished stage whose section is still current and resumes the rest. | source/engine/storage/autotune/storage_autotune.c (stages_after_copy); docs/user/STORAGE_PROFILE.md. |
| --profile | engine | ABSOLUTE path | $XDG_CONFIG_HOME/anemone/storage-profile.json, else $HOME/.config/anemone/storage-profile.json | The storage profile the run writes and serving reads: the copy stage's decisions beside it (.copy.json), the load stage's load section and its progress (.load-state), the Engram stage's engram section and its progress (.engram-state). | autotune (every stage) | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; an absolute UTF-8 path whose folder is this user's alone; without it, and without XDG_CONFIG_HOME and HOME, refused by name; a schema 2 profile (the retired combined tuning's) or another source's is refused before any copy or point | serve and generate read the same default when XDG_CONFIG_HOME is unset or non-empty (or --storage_profile, or ANEMONE_STORAGE_PROFILE). | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli), source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.c (storage_autotune_engram_cli); docs/user/STORAGE_PROFILE.md. |
| --manifest | engine | ABSOLUTE path | the profile path with .replicas.json appended | The replica manifest the copy writes and later runs verify against. | autotune (no stage, --stage=copy) | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; an absolute UTF-8 path | Recorded in the profile. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli); docs/user/STORAGE_PROFILE.md. |
| --target | engine | ABSOLUTE_FILE | the replica search's own targets | A replica file to prepare and verify; repeat for each target (at most the copies a load opens, less the source). | autotune (no stage, --stage=copy) | all placements/recipes | same bytes | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; the replica device policy (--replica_external, --replica_floor_percent) and the folder rule apply | Copies are engine-native; a run that ends unfinished resumes when repeated. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli); docs/user/STORAGE_PROFILE.md. |
| --seconds | engine | 1..UINT32_MAX for replicas create, 1..1700 (--stage=engram 1..1650) | 1650 | The run's time budget: a run that ends before its work is done exits 75 and the same command resumes; without --stage the copy, the load stage and the Engram stage share it, each later stage given what remains (at most its own bound). | autotune (every stage), replicas create | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone | Progress is kept beside the profile. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli), source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.h (AUTOTUNE_ENGRAM_SECONDS_MOST); docs/user/STORAGE_PROFILE.md. |
| --plan | engine | 0 or 1 for replicas create, flag without value for autotune | false | Plan only: check the devices, folders and partials in the run's order and print what a run would do, without copying, tuning, creating a folder or writing a profile; without --stage, one line a later stage says whether it would run or be skipped; the Engram stage's reads no table byte. | autotune (every stage), replicas create | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone | Read only. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli), source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.c (storage_autotune_engram_cli); docs/user/STORAGE_PROFILE.md. |
| --verify | engine | spot / full | spot | full reads every final copy in full whatever its receipt says; spot spot-checks a final that matches its verification receipt. | autotune (no stage, --stage=copy) | all placements/recipes | same bytes | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone | Applies to finals already in place. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli); docs/user/STORAGE_PROFILE.md. |
| --copy_workers | engine | 1..32 | 24 | Copy worker threads. The replicas command runs one drive at a time. Models share one time budget in argument order. For autotune, the copy stage's worker threads, one pool shared by all targets: each takes one 64 MiB chunk through the read, its SHA-256, the writes, the flush, the readback and the compare. | autotune (no stage, --stage=copy), replicas create | all placements/recipes | same bytes | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; 0 and above 32 refused by name | The decisions record it; --copy_workers=4 is the earlier pace. | source/engine/storage/replicas/replica_prepare.h (PREPARE_COPY_WORKERS_DEFAULT); measured on 15 Nov 2026 (96 GiB from the source's NVMe drive, A D D A against 4): one target 4.993 GB/s against 3.617, two targets 4.545 against 2.773, the same bytes and digests. |
| --copy_hash_pairs | engine | 0 / 1 | 1 | Hash the source two chunks at a time in one interleaved SHA-256 pass (1) or one chunk at a time (0); the digests and the manifest are the same. | autotune (no stage, --stage=copy) | all placements/recipes | same bytes | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; the load stage refuses it by name | Keeps one more 64 MiB buffer a worker. | source/engine/storage/replicas/replica_prepare.h (PREPARE_PAIR_SOURCE_HASHES_DEFAULT); measured on 15 Nov 2026 (96 GiB to one target at 24 workers, A D D A): 4.927 and 5.024 GB/s paired against 4.843 and 4.996 (+1.14 %), the same manifest digests. |
| --window_gib | engine | 1..1024 | 64 | The GiB of whole host-only extents a load point reads; the A D D A reads twice the window. | autotune --stage=load | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone | Successive points read different regions of the arena. | source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli); docs/user/STORAGE_PROFILE.md. |
| --points_per_run | engine | 0..78 (--stage=engram 0..72) | 0 (all) | Measure at most this many points before exiting 75 to resume: the load stage's 35 arms in a balanced order and then reversed (70 points), then its eight-point A D D A D A A D confirmation; the Engram stage's grid of 32, each disturbed grid point once more, then its A D D A's 4, each disturbed A D D A point once more in its slot. | autotune --stage=load, --stage=engram | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone | Progress is kept in <profile>.load-state or <profile>.engram-state. | source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.c (storage_autotune_engram_cli); docs/user/STORAGE_PROFILE.md. |
| --qualify | engine | flag without value | false | Enable the stage's candidate section (load or engram) once it names this pack and these copies (the Engram stage's: and serving's flight shape). | autotune --stage=load, --stage=engram | all placements/recipes | same bits | one --name=value token before or after PACK; a stage refuses another stage's options by name (the load stage the copy stage's and the Engram stage's, the Engram stage the copy and load stages'); the copy stage and the run without --stage refuse a load-stage option with the usage alone; a section of another pack or other copies is refused by name | Serving applies an enabled section only to the pack, copies and shape it names; the engram section only while tables are read from disk. | source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.c (storage_autotune_engram_cli); docs/user/STORAGE_PROFILE.md. |
| --help | engine | flag without value | false | Print the stage's usage and exit 0. | autotune (every stage) | all placements/recipes | same bits | none | None. | source/engine/storage/autotune/storage_autotune.c (storage_autotune_cli), source/engine/storage/autotune/storage_autotune_load.c (storage_autotune_load_cli), source/engine/engram/engram_autotune.c (storage_autotune_engram_cli). |
| --tp5_expert_csf | deepseek_v41_flash | 0 or1 | 0 | Load losslessly encoded full448 target expert scales from an A20 sidecar. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o_tp5_csf78 / guarded engine_rnd_o_tp5_join only; experimental original TP5 | same bits intended for storage-only codec; runtime unqualified | Not parsed by this S base; requires owning track merge | Original standalone CSF branch; latest guarded engine_rnd_o_tp5_join/11777a6 also applies: TP5 original raw448/512 and all native-PRO/one-session/flight/THIN/reference-linear gates. Nonzero iff tp5_expert_sidecar is supplied; absolute path required, target layers must be complete40 (or default0 resolving40). Full coverage, metadata, code/scale/source-pack and bounds identities are checked before loading. No partial sidecar or fallback. Guarded join11777a6 supports the individual paths but refuses CSF+third together before sidecar I/O or stage planning. Source availability/host factories do not qualify device fit. | Historical source25/8ba73bde full448 program factory FAILED before device load. Corrected27 repairs W1/W3/W2 engine ordering from W1/W2/W3 storage without changing sidecar ordinals. Guarded join794acd4+style11777a6 passes16release/debug host/factory invocations,151actual-parser controls,all90CUDA images literal27 and zero hooks in8host executables/3newCSF modules. Full448 sidecar274651646720bytes/230400entries has source byte/word proof. Actual five-rank device load/numerics/ring/physical fit/C1 speed remain UNMEASURED. Default0; CSF+third composition explicitly refuses before I/O/planning. No active axis, only held original/balanced/single/decode dependency (R&D log, 5 Nov 2026 14:03,14:20). |
| --tp5_expert_sidecar | deepseek_v41_flash | absolute path | none | Select the full448 A20 expert sidecar for the explicit CSF target codec. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o_tp5_csf78 / guarded engine_rnd_o_tp5_join only; experimental original TP5 | same bits intended for storage-only codec; runtime unqualified | Not parsed by this S base; requires owning track merge | engine_rnd_o_tp5_csf78 only. Required iff tp5_expert_csf1; refuses relative paths, non-TP5, partial target-layer coverage or inconsistent source/layout/metadata. Does not replace the positional original pack or authorize other experimental joins. Guarded join11777a6 supports the individual paths but refuses CSF+third together before sidecar I/O or stage planning. Source availability/host factories do not qualify device fit. | Absolute full448 A20 path remains paired iff tp5_expert_csf1; guarded join794acd4/11777a6 explicitly refuses CSF plus raw384/768 third-share before sidecar I/O/stage planning. Full448 storage/source proof and corrected host factory pass; historical source25factory failure retained. No device/load/fault/lifetime/physical-fit or isolated path-selection performance claim. Defaults absent/codec0, no active axis (R&D log, 5 Nov 2026 14:20; conditional MERGE_REQUEST_v3.md). |
| --tp5_pro_third | deepseek_v41_flash | 0 or1 | 0 | Use raw384/768 TP5 geometry with target head and enabled drafts on a CMP. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o_tp5_third78 / guarded engine_rnd_o_tp5_join only; experimental original TP5 | sum order; new placement arithmetic unqualified | Not parsed by this S base; requires owning track merge | engine_rnd_o_tp5_third78/f388b980 only; nonzero TP5 and exact physical card order0,1,3,4,2. All TP5 original/raw/native-PRO/reference-linear/one-session/flight/THIN/capacity gates remain. Target head and any enabled drafts move to logicalrank3/physicalGPU4/class80; target PRO remains native. Mutually separate from the CSF448 branch, with no inferred composability. Guarded join11777a6 supports the individual paths but refuses CSF+third together before sidecar I/O or stage planning. Source availability/host factories do not qualify device fit. | Guarded join794acd4+style11777a6 passes16release/debug host/factory invocations,151actual-parser cases including127old vectors+24join controls,90literalCUDA images and zero hooks in8release host executables/3newCSF modules. Actual raw384/768 allocation plans pass; no CUDA physical-fit/device/head/draft/ring/generation/rollback/speed proof. CSF+third composition explicitly refuses before I/O/planning. Default0 retains raw448/512/PRO head; no active axis, only held original/balanced/single/decode candidate. Earlier26/f388b980 host proof remains historical (R&D log, 5 Nov 2026 14:03,14:20). |
| --session_snapshot_format | engine | 4 or5 | 4 | Choose the legacy snapshot wire format or the checkpoint-bearing v5 format. | serve (pending P; unavailable in S) | engine_rnd_p only; see source | same bits for exact-copy service policy; target-form qualification required | Not parsed by this S base; requires owning track merge | Branch-only P full prototype f95615f/18. Format5 requires prefill_prefix_stable1 and prefix_reuse_exact2. Stable snapshots require format5; stable/namespace/hard-owner/opened-FD gates remain. Version5 uses a separate header/subdirectory, strict payload and checkpoint layout identity, drains actual LOAD copies and publishes only after ordinary plus optional checkpoint completion. Imported stable provenance is recognized only after verified LOAD. Legacy4 remains the default. | Branch-only P23/b12744b plus test-only80f23b9, default4. Actual format5 eviction/restart LOADs retain25000/25016tokens and260771840/260817920bytes; native/visible output equals cold, HTTP TTFT311.510/282.318ms versus7246.065cold. Actual8192-generated source serializesG8272/255604736payloadbytes. Overall xc38v4 exit1: anonymous child correctly cold-misses under Q hard-owner rule; harness wrongly expected a fork hit. Full checkpoint restart/fork and authenticated import proof remain UNQUALIFIED; prepared40v2 not queued under pause. No namespace or product gate weakened, no automatic axis (R&D log, 5 Nov 2026 13:16,13:28; results/gxc38v4snapshot/partial_read.json qualified=false). |
| --tp5_host_channels | deepseek_v41_flash | 0 or1 | 0 | Exchange TP5 messages through explicitly mapped pinned-host inboxes. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o_tp5_main78 only; experimental original TP5 | same bits intended; composed device proof pending | Not parsed by this S base; requires owning track merge | Branch-only TP5. Nonzero refuses every other placement; TP5 requires original raw448/512, native PRO, relaxed numerics, reference precision/order, one session/flight, THIN rows, wide_rows0, context<=65536 and no composed O paths. Explicit mapped-host allocation/backend qualification is required; no automatic fallback. This branch uses all five devices, including the PRO, without changing its device settings. | Current main78 candidate aab1daf (engine_rnd_o_tp5_main78/source/main.c:906,1413,2946), following 5166a00. Source/CPU-only, no GPU transport identity, physical fit, serving speed or official-exact proof. Candidate original text/balanced/single/decode diagnostic only; no active axis. Direct0 retained. Source21/23 has12 focused checks,54 current-main parser controls and unchanged87 CUDA images (R&D log, 5 Nov 2026 09:34,10:17). |
| --tp5_original_draft | deepseek_v41_flash | 0 or1 | 0 | Own the unsharded original DSpark draft tail on native PRO in TP5. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o_tp5_main78 only; experimental original TP5 | draft-only intended; target-bit and rollback proof pending | Not parsed by this S base; requires owning track merge | Branch-only TP5; all TP5 geometry/allocation gates apply. Nonzero requires speculative2, block5, positions5, rows8, fixed policy0, learned/session acceptance0. TP5 admits original text, one session/flight, wide_rows0, context<=65536, native PRO, precision/reference linear, relaxed numerics, no official HC or composed O paths. Target-only0 requires speculation off. No fallback to a different placement. | Source d9388b7/21 and main78 aab1daf/23 (main.c:908,1522,2946) have CPU construction/parser proof only; current54-case parser suite fixes guard ordering after placement defaults. All40 64K DSpark arena plan is77.335GB PRO and60.581/59.257/59.257/58.669GB CMP plus optional918528000 host bytes: an allocation plan, not physical-fit proof. No generation/rollback/speed/official equality, no automatic axis; held original text/balanced/single/decode candidate (R&D log, 5 Nov 2026 09:34,10:17). |
| --tp_core_queries | deepseek_v41_flash | 0 or1 | 0 | Fuse eligible true-THIN target query projection into the SCORE load. | load, generate, serve (pending N; unavailable in S) | archived M25 frozen32 only; removed from live pure37 and absent from S | same bits intended; safety/reference campaign incomplete | Not parsed by this S base; requires owning track merge | Archived M25 dfd803f/frozen32. CLI nonzero requires TP4_EXL3, ordered BF16 wire, code_wire0, attention_owner0, reference linear order, precision linear profile and pro_emulation0. Effective only on SM80 true THIN target non-index SCORE, <=8rows and same-call/alias/overflow eligibility. BATCH, prefill, draft, index, WIDE/FULL and native120 retain baseline paths; these are fallbacks rather than additional CLI refusals. | Historical M25 prototype dfd803f/frozen32 only; removed from isolated main78 N8dd9dfc/frozen36. Default0/NO MERGE. xd17b passes memcheck/racecheck/synccheck (eight cases each, zero reported errors), then first required fault control fails: generic CUDA launch failure does not prove the intended overflow guard. Later controls, OFF/ON references, native ABA, HTTP and speed remain unrun. Prior loader/LSan failures remain failures. No active axis; proposed code/balanced/single/decode stays held (R&D log, 5 Nov 2026 12:56,13:02,13:29; M25_VERDICT_v4.md). |
| --help-scheduling | engine | flag without value | not requested | Print scheduling examples and measured pause/TTFT tradeoffs without opening a model. | serve | host help; no model or card opened | same bits | Exactly anemone serve --help-scheduling | Exactly anemone serve --help-scheduling; do not append model paths or axis options. Preserve the dedicated help when merging topic routing. | M7d86c45/xp04: all required reference/boot/mixed/decode gates pass; table retains scoped pilot tradeoffs and final default. M12qualified BATCH1024 only; S qualification independent (R&D log, 5 Nov 2026 19:14). |
| --original_queries_piece | deepseek_v41_flash | 0 or1 | 0 | Prepare original query projection pieces for TP4 exact attention. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o only; see source | same bits in recorded current-recipe fixtures; joins unqualified | Not parsed by this S base; requires owning track merge | Original exact TP4_PRO, precision/reference/CMP-reference, native PRO, FP32 wire, wide64..1024; no BATCH, wide-expert, code/owner/split-overlap experiments. | Source74b24a5 completes three Fraser/2K/30K knob0/1 pairs and three XO05 baseline controls, including selected records, prompt IDs, digests, canonical SAVE and active last-target full-vocabulary F32 bits; power restoration passes. CLI prompt+first changes -0.09%/-0.06%/+0.16%; no standalone speed win, HTTP TTFT or serving/join qualification. Default0 retained for later composition. Held original balanced-exactness prefill/ttft candidate; no S axis enables it (R&D log, 5 Nov 2026 02:42). |
| --original_dense_shards | deepseek_v41_flash | 0 or1 | 0 | Shard original full-K attention dense output products and gather losslessly. | load, generate, serve (pending O; unavailable in S) | engine_rnd_o only; see source | same bits intended; device-unqualified | Not parsed by this S base; requires owning track merge | Original exact TP4_PRO, precision/reference/CMP-reference, native PRO, FP32 wire; excludes other O pilots, split/owner/code paths, dead-half/tail variants and alternate products. EXL3 admission unchanged. | O1cb6928/ff91cfe host preparation remains separate from device proof. XO18 dense starts0 of9 planned arms: 197 work seconds remained against a 900-second floor. This is a budget deferral, not a device or numerical failure. Default0; GPU identity/speed and any original balanced-exactness prefill/ttft mapping remain held; no S axis enables it (R&D log, 5 Nov 2026 02:42). |
| --prefill_prefix_stable | engine | 0 or1 | 0 | Use fixed-capacity prefill forms with closed eight-row prefixes. | generate, serve | TP4_EXL3 stable-prefix recipe | sum order (new cold form); same bits relative to its qualified own-cold recipe | Default off; real parser and engine admission apply | Requires TP4_EXL3 BF16 wire, column owners, CE5, gather0, matched FULL/WIDE split forms, batch_thin_bits1, full_steps1/cone1/skip1, chunks1, fast_plan0, both M caps0, reserved prefill, margin>=7, wide1024 or2048; no images; isolated prefix19 refuses session storage (full P23 format5 is a separate unqualified prototype); multi-slot requires prefill-first or order1/2. Growing reuse needs known cold provenance, nonshrinking child, generated/sampling-row clipping, floor8, child cold-plan/cone and post-rounding reach checks; hard-owner authorization is separate. Parent/child must retain immutable stable1 identity. Integrated in merge_batch. | Prefix-only19/8c18f8a on main39980 is P final knob-default0/exact-cache-tier request; do not merge full P80 copy/v5 prototype. Fresh39 six complete cold arms14/19/14,114requests pass unchanged no-loss reader: THIN prefill ratio0.99884138(95%0.99679661-1.00268666),TTFT0.99777899(0.99398414-1.00548634); BATCH prefill0.99985033(0.99910103-1.00116771),TTFT1.00159642(0.99389811-1.00713069). Historical source15THIN strict failure retained. Whole39 exit1 belongs to separate copy32OOM diagnostic, not cold-arm failure. Core174native/checkpoint/1M and shared accepted14/Q11 references pass; standalone19 CLI refs DID NOT RUN. A resulting-main old/new2048/1024 gate still required; no automatic S exact tuple or full official-reference claim (R&D log, 5 Nov 2026 14:32,14:42; evidence/xc39_v3/cold_performance.json; MERGE_v3.md). Integrated prefix-only candidate8c18f8a; no copy32 or snapshotv5. |
| --prefill_small_copy_rows | engine | parser0..32; admitted0 or32 | 0 | Prepare an extra FULL program with bounded padded prefill copies. | generate, serve (pending P; unavailable in S) | engine_rnd_p only; see source | same bits within qualified64K stable1; strict cold/1M admission held | Not parsed by this S base; requires owning track merge | Nonzero requires prefill_prefix_stable1 and every stable1 gate. Additional immutable FULL retains largest physical wide capacity; only padded headless steps with actual rows<=32 select it. Attention-quarter and FFN owner-segment CE copies stop after32program rows; physical offsets, math/owners/reduction and READY/DONE/empty handshakes remain. Ordinary steps exclude this alternative; preparation rejects non-FULL/non-EXL3/non-BF16-CE5 or invalid eight-row bounds (cli_options.c; step_image_programs.c). | Frozen18 xc38v4 full306 native/observable PASS:102cold+204warm, all accepted IDs/selected-logit bits equal own cold;102/102 cold controls equal accepted form14. Short append warm ABA362.311/214.198/362.160ms, ratio0.59301(95%0.58865-0.59810); phase345.339/199.033/344.657ms, ratio0.57608(0.56739-0.58491); tool-cycle warm ratio0.99616(0.91396-1.00434). Strict cold gate FAILS: short ratio1.00116886(1.00069573-1.00243898); tool1.00172992,phase0.92088957. Sampling intervals do not bound hardware drift. 1M readiness fails before token0. Manual/default0/HOLD; no active axes, default or legacy-speed parity. Full window exit1 remains separate from completed306 leaves (R&D log, 5 Nov 2026 13:10,13:28; results/gxc38v4/small_copy_report.json). |
| --image_allow_private | engine | 0 or 1 | 0 | Allow private and loopback HTTP(S) image destinations. | serve | All admitted serving recipes | No change to model arithmetic | Explicit operator opt-in only | Category, exactness, concurrency and focus all leave this policy off. Redirects use the same policy as the first URL. | Host admission policy in source/engine/input/image/image_fetch.c. No speed claim. |
| --image_download | engine | 0 or 1 | 1 | Fetch HTTP(S) image URLs (public destinations unless --image_allow_private=1) through /usr/bin/getent and /usr/bin/curl; 0 refuses them as v0.0.11-beta did (remote_image_url). | serve | All admitted serving recipes | No change to model arithmetic | Operator policy | Category, exactness, concurrency and focus all leave this policy on. | Host admission policy in source/engine/server/server.c and source/engine/input/image/image_fetch.c. No speed claim. |
| --image_tokens | engine | 64..1024 | 1024 | Most prompt tokens of one image: a larger image is resized to fit, aspect kept. | serve | Splits with an image encoder (PP5; a TP4 split of a map with --tp_images=1) | lossy below 1024 (the image is read at a lower resolution); 1024 is the model's own most | Operator policy | Category, exactness, concurrency and focus all leave this at 1024. A request asks for a smaller image with detail low, whatever this value. | Grid rule in source/models/deepseek_v41_flash/vision/ds41f_vision_processor.c, checked against the official image_processor.py's. |
| --image_prefix | engine | 0 or 1 | 1; on TP4_EXL3, TP4_A4NX and TP4_PRO 0 | 1: a prompt with images keeps what a session holds before the first image that session does not hold, its earlier images included; 0: a prompt with one more or another image is read whole, as v0.0.16-beta reads it. | serve | Splits with an image encoder (PP5; a TP4 split of a map with --tp_images=1) | PP5: same tokens and same printed logits as cold reads in the measured conversation; TP4_FITQ (K3): same tokens, logits move as with a kept prefix of text | Operator policy; the splits not measured stay at 0 | Category, exactness, concurrency and focus all leave this at its split's default. --prefix_reuse, --prefix_reuse_tokens and the 3,968-token rule apply as for text. | One conversation, a new screenshot of 1,000 prompt tokens in each turn, 7,339 tokens at turn 6 (22 Dec 2026, before --image_wide_blocks): first token at turns 1 to 6 on PP5 3.32, 3.42, 3.54, 3.65, 3.80, 3.90 s with 1 against 3.83, 6.84, 9.79, 12.78, 15.74, 18.96 s in v0.0.16-beta; TP4_FITQ (K3) 3.42 to 4.03 s against 3.92 to 19.32 s. TP4_FITQ (K3) against cold reads, turns 1 to 6 (ctl18, 22 Dec 2026): 212 of 212 drawn tokens the same, their logits' move 0.223 mean, 0.141 median, 0.569 at 95 of 100, 4.943 largest (one digit whose second token moves with it: probability 0.999998 in both), first to second token's distance 0.197 mean, 1.188 largest; the same conversation of text alone on v0.0.16's code: 224 of 224, 0.203, 0.138, 0.515, 1.750, distance 0.207, 1.068. |
| --image_encoder_by_fit | engine | 0 or 1 | 1 | 1: where --session_slots asks for more sessions than fit with the image encoder on the card the layout gives it, the encoder goes to the card of the same kind with which the most fit, and a line names both counts; 0: the layout's card. An image's rows are then carried to card 0, whose embedding reads them. | serve | PP5, PP5_A4NX and PP5_FITQ2 (a TP4 split's plan chooses its encoder's card itself) | same bits: the same encoder on a card of the same kind, its rows copied | No model or card opened for the choice: trial plans of the start's own fit | Category, exactness, concurrency and focus all leave this on. A layout given with --layout keeps its vision: card N. Nothing moves where the count asked for fits already or where another card bounds it (1M on PP5's default layout). | PP5's default layout, checkpoint 1214, by the start's fit with --image_session_rows=8192: 512K 11 -> 12 sessions, 256K 17 -> 22, 128K 25 -> 31, 64K 32 -> 40; 1M 6 and 6. Started at 128K, --session_slots=max: 25 -> 31. Same bytes from the encoder on each of the four CMPs at 1,120 and 1,344 pixels a side. On a quiet machine: first token of a prompt with 20 images of 1,344 pixels 10.7 -> 10.8 s; a text stream beside one such image 178 -> 181 to 183 tok/s (196 alone). |
| --image_session_rows | engine | 0, or N to 8192 | 0 | The rows a session's window of its images holds on card 0 of a layer split, 10 KiB each (on a TP split on every card). 0: 8,192 on a layer split, 80 MiB a session, less only where that lets more of the sessions --session_slots asks for fit, and then as many as those sessions leave room for; a line names both counts; on a TP split the least. N: that many. The least is --wide_rows + 3,072 (at most 8,192): every image a step can reach. | serve | PP5, PP5_A4NX, PP5_FITQ2, and the TP splits with an image encoder | same bits: the steps' sizes and every row stay the same; a prompt with more images than its window holds has the next ones encoded more often | No model or card opened for the choice: trial plans of the start's own fit | Category, exactness, concurrency and focus all leave this at 0. At --wide_rows=1024 the least is 4,096 rows, 40 MiB a session. An N out of range is refused. | A prompt of 20 images of 1,000 tokens in steps of 1,024 rows stops for new images 3 times at 8,192 rows, 5 at 5,120 and 7 at 4,096, each time until its steps in flight have ended (counted on the host). PP5's default layout, checkpoint 1214, by the start's fit, 8192 -> 0: 256K 22 -> 23 sessions (7,168 rows each), 128K 31 -> 40 and 64K 40 -> 54 (4,096); 1M 6 and 6, 512K 12 and 12. Started at 128K, --session_slots=max: 31 -> 40 (4,096 rows); on a quiet machine the first token of a prompt with 20 images of 1,344 pixels then comes after 11.5 s in place of 10.8, with one image after 0.77 s in both. |
| --image_queue | engine | 0 or 1 | 1 | 1: a prompt's images are encoded on a queue of their own on the encoder's card, each queued whole, beside the steps of other prompts and of decoders; the image's own prompt waits for them, and so does the start of a request without new images in a session whose last request had some, for at most one image of each other session; no other prompt and no decoder waits. 0: an image takes a turn between the steps for each of the encoder's 32 layers, and each turn waits until every step in flight has landed. | serve | PP5, PP5_A4NX and PP5_FITQ2 (a TP4 split's steps take every card at once, so there images keep their turns) | same bits: the same launches in the same order | The queue's priority stands between a chunk's (behind it) and a decode lane's (ahead of it). | Category, exactness, concurrency and focus all leave this on. | PP5 R5, first tokens, a picture of 1,344 by 1,344 pixels (1,006 tokens) sent 3 s behind a cold prompt of 53,862 tokens, 22 Dec 2026, 0 -> 1: six sessions of 1M, encoder on card 0: picture 14.0 -> 4.0 s, prompt 17.4 -> 10.5 s; twelve of 512K, encoder on card 3: 14.1 -> 3.9 s and 17.5 -> 10.3 s; the picture alone 0.86 to 0.89 s either way, the prompt alone 9.9 s. A decoder's largest gap beside a picture is 73 ms either way; as many sessions fit at every context; the same texts. |
| --anthropic_messages | engine | 0 or 1 | 0 | Enable the bounded Anthropic Messages text, image and client-tool endpoint. | serve | All otherwise admitted serving recipes | Protocol adapter; no arithmetic selection or exactness qualification | Default off; supported version header and strict request validation required | Reuses native engine, user queues, ownership and cache isolation. Enabled/adaptive thinking uses native effort and an enforced budget; top_k is a shared request control. Unsupported blocks are refused. See docs/ANTHROPIC_MESSAGES.md. | CPU contract and client tests are separate from native-model qualification; no speed claim. |
| --chat_render | engine | 0 or 1 | 0 | Answer `POST /v1/chat/completions/render` with the token ids of a chat request's prompt, for a cache-aware router. | serve | All otherwise admitted serving recipes | same bits | G0 | Default off: the path is then unknown (404). The server's one connection thread renders and encodes the whole prompt, and every open stream waits meanwhile: 76 ms (1,214,000 tok/s) for 92,290 tokens. Allow it for a router, not for clients of their own. Requests with images are refused. `GET /load` needs no option. | source/engine/server/server.c; tests/engine/server/server_render_test.c. No axis maps it. |
| --session_fork | engine | 0 or1 | 0 | Copy an eligible same-owner prefix into an independent child session slot. | serve | Qualified stable-prefix TP4_EXL3 recipe | same bits for exact-copy service policy; target-form qualification required | Default off; cache_scope0 and qualified producer capability required | Startup requires cache_scope0. Runtime needs prefix reuse, >1slots, max_tokens>0, healthy engine and no prior attempt. Idle/read-unleased donor: different full namespace, same authenticated hard owner; hints confer no authority. Cold-plan kept>0, reach>=kept, reach-kept<=3968; ordinary state only, never checkpoint-only. Reserve/check real generations/read lease, drain copies before publication; failed/cancelled accepted clone clears destination history and may retry cold only if engine healthy. Backend failure poisons the engine; no aliases. Growing children additionally need P stable1 provenance; no invented snapshot/checkpoint proof (Qfork main.c:947,1377; server_forks.c:19,34,130,205). Latest native92af3e2 requires stable1 for every new cross-session copy; stable0 falls back cold. Existing legacy same-session behavior is retained, not newly qualified bit-exact. | Q92af3e2 is integrated default off. Complete gpq12 fresh24-request legacy fallback supplement passed; gpq11 retains its earlier whole-job failure. New cross-session copies require stable1; donor ownership, namespace, leases and generations remain checked. An integration smoke on main is independently required (MERGE_A21_v4.md). |

Diagnostic environment switches (not axis defaults):

| Environment | Values / default | Scope / exactness | Gate / interaction / evidence |
| --- | --- | --- | --- |
| ANEMONE_DIAG_STATE_DIGESTS | presence; absent | generate, serve, same bits observation | Emits each session's state digests; refused with --session_pool=elastic; cli_run.c near shutdown; unmeasured overhead. |
| ANEMONE_DIAG_DRAFT_STAGES | strtoul stage count; absent=3 | draft-only diagnostic candidate; gate D | Caps draft stages at3; no strict CLI validation; the model's builder unit; unmeasured, target-width/bit invariance not established by this metadata. |
| ANEMONE_DIAG_DRAFT_SKIP_FFN | exactly1; absent=off | draft-only diagnostic candidate; gate D | Omits draft FFN work; stage probes only; the model's builder unit; unmeasured, no qualified serving/verified-bit claim. |
| ANEMONE_DIAG_DRAFT_PROBE | presence; absent | draft-only diagnostic candidate; gate D | Requires a batch join kernel; writes intermediate probes instead of normal draft logits; diagnostic path, unmeasured, no qualified normal serving or automatic axis. |

Current S source is8d6bb95, the clean main5029986 merge after doc errata3762ba0; the S09/f139 frozen inputs
remain historical and unchanged. The merge note of a development build of 5 Nov 2026 (06:23) is the source boundary for the six merged cache
controls. P/Q/R scope updates below retain their actual frozen epochs through06:23; P small-copy is pinned
separately to6413c72. S06 target-bit qualification remains corrected at04:38, with N/R attribution limits
at05:12/05:19. Prior main75d3d17 O/HC and main242e6ef N controls remain inherited unchanged.
The product CLI matrix above and its fresh S inventory remain the completeness boundary: component APIs,
packet-only environment controls and CPU arithmetic hypotheses below are not extra accepted Anemone
options and do not increase product CLI row counts. Numerical defaults come from the corresponding fresh
Linux probe, not a newer N packet's initializers or historical usage text.

Current S8d6bb95/main5029986 parses official_hc_rows with range0..8 and preparation-admitted values
0/1/3/4/8, default0. The nonzero runtime form remains original PP THIN only; TP, WIDE, draft, vision
and EXL3 HC composition are unsupported. Source availability is not exact-axis admission.
XR06 closes the corrected carried-input HC replay and observer gates, not complete runtime composition,
logical-state equality, generation or verifier-width invariance. The component results must not be promoted
to an exact-axis recipe. Separately, XR09 qualifies original PP THIN HC0->HC1 short-driver means
C1 12.651->13.951ms and C8 15.419->16.593ms; these are explicit HC runtime observations, not full exact-form
composition or S EXL3 costs. XR12 merged HC captures preserve XR09, while its complete campaign remains
failed on a missing WoA profiler report/export. O core/query and corrected wide numerical
fixtures now pass within their independent epochs. S also parses default0 original_batch,
original_chunk_core, original_dense_staged, original_wide_experts and tp_pipeline_overlap.
The original_queries_piece and original_dense_shards selectors are still absent from S and retain their
separate branch-only rows; neither is silently promoted by this merge. Historical dense-shard device
work remains budget-deferred in the reviewed epoch.

Legacy original TP4_PRO serial depth 2 and PP5 depths 2/5/8 already run on main 7d86c45/S with the new O
switches omitted; they do not require an unmerged O builder/driver port. Existing S original balanced/decode
tuples retain their generated mappings. O09 prefix_reuse=1 warm rates remain historical evidence and do not
qualify S prefix_reuse=0 recipes. New overlap/BATCH/wide/core/query/dense joins still need their own gates.

M scheduling, shared Engram and dense_staged0/8/16/32/64 remain integrated. Earlier S/main242e6ef introduced exl3_tc_product_blocks0..592 and tp_decode_round_once0/1, both default0, and admits
batch_core_once0..3 (then default2) and draft_session_acceptance0..11/default0. Current placement-dependent defaults are below. These are now primary
S options/ranges, not unavailable N rows. Modes10/11 are present in the actual S parser and engine;
their presence does not imply a new active axis recommendation. The product-grid default0 keeps the
148-block grid; nonzero is raw tuning only. Round-once1 changes target arithmetic and is raw research
only: N's own control/repeat C1/C8 serving result is18-25% slower, full-vocabulary quality was deferred,
and no axis selects it. Fresh merged S qualification is separate from those N receipts.

Current S merges verified main39980c7 as3d883e5. Omitted EXL3 CLI fields now select
fixed5/policy0 for trueTHIN1slot, or RATE2 for BATCH/configured slots>1, learning1, costs14300/0/690
and core3. Other placements preserve each omitted field's legacy policy1/learning0/costs12700/2200/2700/
core2; explicit fields and API defaults stay unchanged. A sole batch_step_us0 explicitly disables planning;
zero cannot occur in a multi-entry cost list. Automatic prices require omitted policy/costs plus the exact
measured reference/BF16/DSpark5/core2-or3 geometry and canonical rows/verifiers; explicit policies retain
no-automatic-menu behavior. Existing axis tables continue to set their documented explicit controls.

N31/dbd1219, byte-identical ordinary binary to a development build of 5 Nov 2026 (de617b4f), passes both-width references, all code
cells and fullmixed112cross/96self per arm. The maintainer accepted that default bucket under the owner's
faster-identical rule, treating the observed small Fraser shifts as noise. S's older strict zero-margin
S06 prior-pair screen remains failed; neither those observations nor its limits are rewritten. New current-main
controls use a development build of 5 Nov 2026. Existing frozen S10 measurements keep their original e4c188e/5029986 provenance;
profile/axis admission remains separate from raw-default selection. No implicit axis default is chosen.

Existing FIXED0/session0/learn1 plus a BATCH cost menu already permits full available local depth for
unplanned/single-owner flights and joint economic caps for planned multi-owner flights. It is an existing
proposal-policy setting, not a new concurrency selector; draft-only exactness requires gate D. Same23 code C1/C2/C4/C8 rates are
265.99/283.91/364.49/443.63 versus RATE2+menu 240.42/289.76/361.20/438.26 tok/s. Its full mixed control
passes 112 cross/96 self identities. Pure fixed/no-menu wins the identical-prompt code matrix but loses the
recorded diverse mixed subset; RATE2's direct full mixed gate remains unmeasured. No automatic combined
score or universal axis choice follows (R&D log, 5 Nov 2026 02:37).

Controlled S06 THIN result, 5 November, 04:38 CET: canonical fixed policy0 in
gxf_s06_code_single_short passes both full 8/256 selected-record references and 15 C1 MiaAI
native/text/finish checks. Code/prose/structured C1 rates are 230.959/158.954/330.108 tok/s;
cold prefill is 3909 tok/s with cached0; Fraser C1 median/worst is 1379.4/1395.1 ms. These numbers
belong to that fixed0 tuple, not a mixed-traffic/pause or full-capacity qualification.

With canonical tp_head_shards=1/tp_head_stream=1/tp_draft_shards=1/tp_draft_layers=0 unchanged, changing only
draft_policy=0 to1 fails the 30K selected-record gate: all 8 IDs agree, but 6 selected F32 logits differ,
maximum about 7.63e-5. The policy1 selected file MD5 ff1489cffe4194bb52fe36eef08056c9 exactly matches
S04gxf15's older unsharded policy1 output. The earlier joint mismatch must not be attributed to
head sharding. Width/form-dependent target arithmetic versus selected-logit provenance remains
under investigation; this selected-record result is not a full-vocabulary deviation metric.
N05:19 identifies the stored field as target sampler global_logit, not draft confidence. THIN1 versusTHIN8
selection and dense-stream versus eligible multirow head-MMA are possible concrete dispatch boundaries,
but neither head nor sharding is isolated until committed-token normalized BF16 head operands and
kernel/arguments agree. Earlier target forms remain possible causes. The R&D log (5 Nov 2026 05:12) also retains XR09's original
PP C1/C8 full-F32 invariance; concurrency alone is not a general explanation. The original fixed-M1 head
component is not proved to preserve S's current fixed-EXL3 baseline and supplies no balanced-policy repair.
No current THIN policy1 speed is measured. Policy1 remains an available raw recipe/default, while this
THIN tuple's same-bits-to-fixed-canonical balanced admission is unqualified. No CLI default or axis setting is
changed by this metadata correction. Source: evidence/xf_axes_numerics_v3/thin_current_30k.* and
R&D logs (5 Nov 2026 04:38) CET. Independent teacher-capture repeats do not turn the later failed
ordinary selected-reference gate or unattempted subsequent arms into a complete numerical-job pass.

P frozen14/4942b8a repairs the private PADDED empty handshake and passes its new/old both-width references
and 68 own-cold native growing-prefix/repeat comparisons. Private allow_empty_payload is not a product knob.
The original xc28 exit1 and corrected high-water audit remain distinct. Later xc36 passes174/174 native
ID/selected-bit mixed/stress comparisons and actual checkpoint restore, but outerexit1 is retained:
its old0 1M-slot control fails model planning before weight load, so no stable1 1M boot/copy was measured.
Own-form114coldABA/actual1M-follow-up/newest-main gates still bound conditional knob/off admission. Owner05:20 accepts
stable1 as an exact-tier cache form for qualified fixed TP4_EXL3/BF16 text, with new references alongside old0;
it is neither original-weight equivalence nor a raw/default/automatic-axis change. P6413c72 now implements
prefill_small_copy_rows, separately branch-only/manual/default0 and absent from frozen14/15 and Q's join.
Its reported host copy-byte savings are not GPU, TTFT or graph-memory evidence. Snapshot-v5 remains a proposal.

Q final06's gpq05 cold-control bracket and the real-client gpq06 are closed within their frozen epochs.
The newer main5029986 merge passes both-width8/256 identity and the two-user stateless Chat/Responses
smoke06:15:58-06:19:13, plus its reported109ASan/12TSan, headers/CLI/default/image/release qualification.
The earlier helper-permission failure happened before the binary ran and remains retained. Current S8d6bb95
now parses prefix_reuse_exact, cache_scope and the four session thresholds with actual defaults0/0/30/1024/256/120;
these are primary S rows, not branch-only P/Q controls. Nonzero exact reuse in this merged source still
requires same-length cold provenance, refuses snapshots/images and refuses a session directory; it does not
include P stable1 growing-prefix or Q session-fork changes. Scope0 retains full namespace equality.
Qfork's latest reported frozen08/8c494b8 joins P7128f76/core7849c23/server239, with full joined host gates
passing06:14; that does not close queued weightless gpq07, child T0/reference/performance or growing-prefix
gates. S still lacks session_fork and P stable/small-copy. Store:false and snapshotv4 are now integrated;
stateful response chains have no selector. Service/cache policy remains orthogonal to four axes
(R&D logs, 5 Nov 2026 06:14,06:21,06:23; merged S main.c:935-946/server.c:66-135,1232).

N's same-binary prefix1 order2->0 code-only warm probe measures the existing prefill_order selector;
its47records/arm retain paired cache classes and T0 text/count/finish. C4/C8 gains do not close M/O's
long-prompt continuity or all-category/mixed gates. Its C1 is one-owner BATCH8, not THIN; frozen24 has no
batch_step_us cost menu. Existing original O gates use prefix0/order0 and do not qualify that EXL3 warm tuple.
O's new TP5 lossless CPU storage census and memory arithmetic plan do not provide CUDA decode, residency,
two-layer/full-model or C1 evidence; no TP5 selector/axis is promoted. The isolated original BATCH8/1 research
uses existing batch_rows/verifiers and must retain common-prefix/maximum-segment PRO-tail guards; current
original_batch defaults0 and legacy48/8 admission stay unchanged (R&D log, 5 Nov 2026/M05:17,05:32; R&D log, 5 Nov 2026 05:27,05:41).

The temporary N prefix-alignment option was retired in 2af7162 and has no catalog row or axis setting.
M's unqualified prefill product-grid proposal is absent from the clean source. N's device-confidence mask
and G07 shared-slice redistribution have no implemented selectors. M25's branch-only selector is documented
above; no active tuple selects it. Neither numerics=official
nor a complete automatic prompt-to-decode reference policy exists. None is silently added by this catalog.
The G0/T/B/F implementation gates and D target-bit evidence qualifier are part of each row's stated contract.

Track R components and packet diagnostics (not product CLI options):

| Form / control | Values / default | Actual availability and admission | Evidence / scope |
| --- | --- | --- | --- |
| HC source-shape / staged APIs | Actual R and reference F each 1/3/4/8; no separate staged runtime default | anemone_official_hc_shape_prepare retains dot47 at F1 and source owners/folds at F3/4/8. Staged replay is a component alternative, not a serving flag. The distinct official_hc_rows selector is the restricted S runtime row above; complete composition remains held. | XR06 passes 64 crossed direct/staged complete HC sites and 48 fixed-F HC prefix comparisons; complete runtime/speculation remains open. FIXES.md:23-26; engine_rnd_r/source/official_hc.c:56. |
| Two-pass F1 HC API | Actual R1/3/4/8, fixed F1; 4512 scratch bytes per actual row; no runtime selector/default | anemone_official_hc_partitioned_prepare, commit b2c9a22. Caller owns disjoint F32 scratch and both ordered launches; old direct form retained. No model/runtime caller or automatic axes. | XR07 complete original-input attention/FFN, direct preservation, all12 fixed-F1 prefixes and four sanitizer gates pass on CMP0/PRO2. Direct->two-pass attention us CMP R1/R8 11.344/18.464->8.728/18.216; PRO8.190/8.204->6.140/10.234. PRO R8 regresses; no universal faster/free or C1/C8 integrated-step claim. evidence/xr07/round2/xr07_components_review_v2.json retains failed v1; official_hc_partitioned.c:55; FIXES.md:24. |
| Source-shape BF16 norm API | Width 512/1280/5120; actual R and reference F each 1/3/4/8; no serving selector/default | anemone_official_norm_shape_prepare. Reference shape and actual extent are independent; F32 pooled compressor/indexer norms and arbitrary widths are outside admission. | XR06 crossed norm/prefix/sanitizer controls pass. CMP5120 R1/F1 warm 5.464 us versus legacy 3.312; PRO 4.109 versus 2.058. Separate-process component costs, not C1/C8 step costs or a no-loss claim. official_norm.c:32; FIXES.md:27. |
| Independent BF16 RoPE API | Width 64 or 512, heads 1..64, rows 1..8, inverse 0/1; no serving selector/default | anemone_official_rope_prepare, commit 498b2ec; identical or disjoint input/output only. Retains explicit BF16 assignment and the recorded FMA form. | Source admission exists; XR06 qualifying rotation cells remain fixture-scoped, not universal hidden-F32/runtime order proof. Separate component and joined-model costs/gates remain distinct. official_rope.c:30; FIXES.md:29-30. |
| Fused window composition API | Width 512; actual R and reference F each 1/3/4/8; no serving selector/default | anemone_official_window_prepare, commit 239d604: source norm owners/tree, BF16 weighted norm, RoPE/BF16 assignment, group32 FP8 roundtrip. Logical BF16 output; no runtime FP16-cache scatter or model caller. Independent passes retained. | XR08 all32 crossed cells,24 fixed-F prefixes, three-pass/fused output/mean/inverse preservation and eight sanitizer captures pass. Separate->fused us for R1/F1,R8/F1,R1/F8,R8/F8: CMP6.336/6.800/7.264/7.744->4.264/4.288/6.152/6.136; PRO4.108/4.157/6.141/6.141->4.094/4.092/4.109/4.109. Excludes legacy producer/cache scatter; no full-step/free claim. evidence/xr07/round2/xr07_components_review_v2.json; official_window.c:28; FIXES.md:30. |
| Independent FP8 roundtrip API | BF16 group32 E4M3/E8M0 roundtrip; recorded R1/3/4/8 and separate/in-place forms; no model selector/default | anemone_official_roundtrip_prepare. Window KV and inverse-RoPE pre-WoA barriers are different composition sites; EXL3 weight decoding is a separate operation. | Original-input component/codec and sanitizer scopes pass. Runtime insertion and cache/verifier composition remain unqualified; inserting a locally correct barrier need not improve full-model distance. FIXES.md:32-33. |
| TRACK_R_LAYER0_QR_REFERENCE_ROWS | 0/1/3/4/8; absent or 0 retains old diagnostic path | Packet capture_layer0_window_v1.c only; no anemone product flag. Original PP THIN serial L0 observer; independent norm shape, not automatic whole-network repair. | XR06 QR0/1/8 stored L0 values agree; the actual saved PP query path already matches the original prompt fixture. No measured repair benefit. capture_layer0_window_v1.c:689; R&D log (5 Nov 2026 02:46). |
| TRACK_R_LAYER0_OUTPUT_ROUNDTRIP | 0/1; absent or 0 off | Packet observer only; optional attention-output roundtrip before grouped WoA. No serving selector. | XR06 codec/upstream-preservation gates pass, but original-prompt logit RMS changes 0.539166->0.882317 while upstream core/window input is wrong. Not a complete model improvement or generation proof. capture_layer0_window_v1.c:684; R&D log (5 Nov 2026 02:46). |
| TRACK_R_LAYER0_WINDOW_REFERENCE_ROWS | 0/1/8; absent or 0 off | Packet observer only: original PP THIN serial L0, one row/session0, positions0..7; retained norm/RoPE with diagnostic host transfers. No runtime selector. | XR11 source/control/codec gates pass. XR12 HC1+windowF1+windowRT1+outputRT1 matches actual cached1 L0 residual163840/163840 and carried-pre/FFNnorm endpoints. Not every L0 operator or all40/logits: those still differ. The separate window BF16-to-FP16 mapper still admits only8704 exactly representable words; all-finite private-core identity below does not widen this cache domain. capture_layer0_window_v1.c:703; window_join_impl.h; exact_half_carrier.h; R&D log (5 Nov 2026 05:30). |
| TRACK_R_LAYER0_WINDOW_ROUNDTRIP | 0/1; absent or0 off;1 requires nonzero WINDOW_REFERENCE_ROWS | Packet observer only; adds group32 roundtrip to the preceding window diagnostic. No serving selector, production default or automatic axes. | XR11/12 joined fixture observations pass in the explicit preceding scope; outputRT erases the small private-core difference on this fixture. Complete XR12 exits1 because WoA profiler report/export is absent despite15 data/sanitizer processes exiting0. Cache rollover, arbitrary positions, prefill/decode, verifier and speed admission remain unqualified. capture_layer0_window_v1.c:712; evidence/xr12/round2/review; R&D log (5 Nov 2026 05:30). |
| Actual M1 head arithmetic component | Actual R1/3/4/8; output cuts positive multiples4 up to129280;16 strided chains and8/4/2/1 halving; no runtime selector/default | anemone_official_head_prepare and anemone_official_head_reused_prepare are present in main75. Independent direct/reused GPU components, no model/runtime head caller. Product domain: finite BF16 input/weights, normal F32 or signed-zero products and finite partials. Actual M1 and auxiliary M8 remain different targets; no R>8. | XR11 all20 records/card, original-input/direct-reused full-vocab/cuts,12 fixed-M1 prefixes,4 cut joins and4 sanitizer captures pass CMP0/PRO2; CPU9-head/1163520-value proof retained. Direct R1/R8 ms CMP1.497/11.212,PRO0.839/6.665; reused2.653/3.198,1.386/1.534. R8 improves/R1 regresses; generic dense control is not selected serving baseline. CPU host tests overlap lease04:31:45-04:36:43. No integrated step/share, S fixed-EXL3 preservation or verifier/rollback proof. official_head.c:44,99; evidence/xr11/round2/xr11_head_review_v1.json; COSTS.md:93. |
| Existing BF16 core assignment before inverse RoPE | Existing arithmetic; no new flag/default/operator | core_output_bits already rounds the normalized core value to BF16, widens that rounded value for inverse rotation, then rounds the rotated result again. This is not a missing barrier to add. | XR08 source/kernel audit and XR12 private-output replay retain the assignment while pure/inverse outputs still differ in4/5 BF16 values on the fixture. No incremental work or separately isolated epilogue cost; full core/cache/verifier invariance remains unqualified. S source/models/deepseek_v41_flash/attention/kernel_attention_core.cu:547-575; R FIXES.md:32/R&D log (5 Nov 2026 06:09). |
| Private core-output / signed-zero identity observer | Packet TRACK_R_LAYER0_CORE_SHADOW0/1; absent or0 off; no serving selector | Replays unchanged values into private output; normal epilogue plus positive/negative-zero inverse rotations reconstructs source BF16 signed zeros. Diagnostic original PP L0/R1/session0 scope, not a new cache carrier or target operator. | XR12 native/memcheck/racecheck CMP0/PRO2 recover all65280 finite BF16 patterns,65536checks/run. Private core differs4/262144 BF16 beforeinverse,5 afterward; outputRT erases this fixture's difference. WoA12/65536 differs,WoB0/40960; raw router1537/3072 F32 differs while experts/routed/shared/residual BF16 match. Endpoint equality is not full-L0/model proof; campaign exit1 and unmeasured WoA geometry retained. capture_layer0_core_v1.c:736; core_identity_card_test.c; recover_core_identity.py; evidence/xr12/round2/review; R&D log (5 Nov 2026 05:30). |
| Cached-M1 router projection component | Fixed384x5120; actual R1/3/4/8; BF16 input/weights,F32 output;32 chains,16/8/4/2/1 halving; no runtime selector/default | anemone_official_router_projection_prepare, final8a6315f after3dbda8d/a6b8686. Source API/kernel only, no gate/expert/model/runtime caller; separate from head16-chain arithmetic. Normal F32 or signed-zero products and finite sums required. Original BF16 weight values are checked before diagnostic conversion; EXL3 operand/domain/runtime proof absent. | CPU6264-form search matches3072 original cached-L0 router F32 values; four builds,8 focused host checks,184headersx3, module/release audits reported. XR13 frozen8a6315f/85inputs awaits GPU component/prefix/sanitizer/cost and guarded L0 replacement; no serving speed or automatic exact-axis promotion. official_router_projection.c:28; kernel_official_router_projection.cu:1; R&D log (5 Nov 2026 05:30). |
| TRACK_R_LAYER0_ROUTER_REFERENCE | Packet0/1; absent or0 off;1 requires TRACK_R_ROUTER_WEIGHT_REFERENCE=path to exact384x5120 BF16 matrix | Packet capture_layer0_router_v1.c only; no product CLI option or runtime selector. Original PP THIN L0/R1/session0/positions0..7 only; mutually exclusive with CORE_SHADOW. Retains original input/output, then replaces raw logits with the independent32-owner product only after all1966080 GPU F32 weights equal the frozen BF16 widenings. File length must be exactly3932160bytes; nonexact/nonfinite/different weights refuse with no rounding fallback. | Frozen XR13 control/repair/repeat, device prefix/sanitizer/cost and guarded join remain pending at06:12. Host transfers/weight scans are diagnostics, not C1/C8 serving costs or full gate/later-layer/width/cache/rollback proof. Held exact-tier dependency only; EXL3 implementation/domain/runtime proofs absent. capture_layer0_router_v1.c:793-808; router_join_impl.h:11,36; FIXES.md:41; R&D log (5 Nov 2026 06:09-06:12). |
| FP8 K32 RN/RZ and alignment hypotheses | CPU arithmetic forms only; no device API or runtime selector/default | reconstruct_fp8_rz.py and search_fp8_alignment.py investigate original FP8 accumulation. EXL3 decoded/codebook products need their own implementation and domain proof. | 317440 saved BF16 outputs match selected hypotheses, while guarded F32 matrices still have counterexamples. Do not label a BF16-only match universal MMA equivalence or a runtime repair. FIXES.md:35-37. |

XR17b update, 5November10:48: packet CORE_FORM7, LAYER0_MISSING_RECORDS1 and LAYER0_WOA261
are diagnostics/guarded joins, not product CLI/defaults. The early independent reader10:42:37 passes
all six sparse-core F32 grids, every observed L0 boundary/residual163840/carried-pre32 and routed/shared
expert/quantization records on eight serial cached-one positions. The BF16 WoA join closes12/65536
differences; its privately staged64MiB exact BF16 weights and transfers are diagnostic costs. Complete
40-layer/logit/generation/verification/cache/serving proof, composed cost and EXL3 runtime port remain open.
Model26 differs from native PRO in952/16777216 intermediate and3/65536 final F32 values despite BF16
equality; a new CPU operand-anchor hypothesis still needs device proof. These later scoped positives
supersede earlier pending L0 observations above, not their historical source or overall-failure status
(R FIXES/COSTS.md and R&D log, 5 Nov 2026 10:48). No exact-axis admission or free claim follows.

Original balanced-distance diagnostic: O's actual-driver xo03 PP5 and TP4_PRO cached-one captures
use the same eight teacher IDs as xr06_serial_fixture_v2, no drafts, native PRO, original pack517258440704B,
reference CMP/linear order and precision profile. Both placement captures are literally equal. Aligned
xo16_serial_reference_distance_v1.json compares1,034,240F32 values against R's original hybrid parentPRO2 /
unchanged sparse coreCMP0 source:1,034,238different, maximum4.2760492563/RMS0.5683911806,
KL(reference||candidate) mean0.0407171825/max0.1449727082, argmax8/8. Source manifesteef6679cfa643ad6cf8170467e28467981d5785ecb4d8b3405da1e019ebf29cd;
O source75 replays equal those baseline captures. These are measured eight-teacher-position diagnostics,
not allPRO reference, corpusPPL, generated-sequence agreement, currentS10 full-model distance or
official-exact admission (R&D logs, 5 Nov 2026 09:26, 10:25).

Latest branch qualifications (5 November15:24 checkpoint): P current-main39 complete114 cold arms
pass the unchanged no-loss reader; historical source15 strict THIN failure remains. Prefix-only19 is a
knob-default0 integration request with standalone CLI/resulting main references still required; full P80
copy32/v5 must not be merged. Copy32 full306native passes and short/phase warm TTFT falls40.7%/42.4%,
but strict cold and actual1M CUDA graph OOM gates fail. V5 has actual LOAD, not a qualified authenticated
checkpoint/fork composition. Q11 passes both reference families,64canonical requests and actualpi;
fallback times out before its last readiness, so whole11 staysfailed and all24fresh fallback controls
await12. Earlier10 legacy selected-logit discrepancy remains. New copies require stable1 plus hard owner.
N M25 remains NO MERGE and absent from isolated pure37. Order3 completes255paired responses plus both-width references on frozen35,
but strict cold continuity/Fraser/warm gates FAIL despite warm code gains; new-default source/three-pass proof remains open;
protected canonical/exact-prefix/fork joins remain excluded. O corrected CSF27/guardedjoin11777a6 host
factories now pass; earlier25factory failure remains historical. CSF+third refuses before I/O/planning;
physical fit, actual device ring/head/draft/numerics and serving speed remain unmeasured.
R XR20 has nineteen passing component/sanitizer phases, but overall exit1: H64 PRO replay refuses141312B
shared memory before launch. Engram128 matches327680BF16 values/card, FP4 division/midpoint all101calls/
262656values/form/card, compressor32-owner24576F32/card; component scope only, all new costs unmeasured.
Complete L1/later layers/head/generation/reference-axis composition remains held. R later resident XR22
is queued after its owner-only resume; CPU audit finds15/10485760BF16 query values change under FP16
conversion. This source-domain observation does not qualify a live operator, serving knob or fast form.
S xf19 both raw-main fresh M->mixed windows now complete/independent-readerPASS, cards freed15:20:43.
BATCH/THIN C1 whole-window128.661/122.756tok/s and C8burst181.848/122.622;112cross-family
request/text/reason/native-count/finish signatures agree. The two-recipe90%mixed screen passes, but
SSE repeat+4.747ms has different preceding traffic and is not a waived zero-latency gate or axis admission.
Actual numbers/scopes are generated in the axis appendix; numerical settings/holds remain unchanged.
Owner13:15 pause applies: finish already queued qualification and current code/test commit, then pause;
no new S experiment is admitted. No branch outcome automatically selects an S tuple.

These R forms map only to held exactness=exact dependencies for compatible non-vision categories,
concurrency and focus values. Potential EXL3 reuse requires its own operand/domain, implementation and
runtime proofs and the label **reference arithmetic (EXL3: not official-exact)**. Balanced keeps today's
arithmetic; R supplies no qualified fast form. C8 concurrent requests do not imply actual R8 or reference
F8. The canonical cached-one-token target and prompt-eight target remain distinct. No full C1/C8 step
cost, verification invariance, generation identity, corpus PPL or automatic axis admission is inferred
from these components, packet diagnostics or CPU models.

<!-- generated-axis-table -->
# Axis table

Generated from `tools/cli/axes.json` (the engine's sections) and `tools/models/deepseek_v41_flash/cli/axes.json` (the model's) by `tools/cli/generate_axes.py`.
Registry SHA256: `3624e1074c21606080162228b98ba4f4219ba0ba425bd6a3a90fe7ccb18f425b` (engine), `38d674850e788193281739a2d974bf6627927134a42fb0fd05dcab899ccbd495` (model).

The four selectors apply to generate, serve and capture. Capture runs one session and refuses multiple. There are no selectable names or aliases.

| Axis | Values | Meaning |
| --- | --- | --- |
| `--category` | code / prose / structured / vision / balanced | Workload kind; balanced is beneficial across the applicable measured workloads. Scope and missing mixed-user gates remain explicit per strategy. |
| `--exactness` | exact / balanced / fast | Exact requires the pinned original arithmetic, state, sampling and execution contracts. Balanced admits scoped zero-added-error or empirically established noise; fast also permits a separately qualified accuracy/speed tradeoff. Identical admitted non-lossy balanced plans are available at fast without adding arithmetic changes. No noise tolerance is inferred. |
| `--concurrency` | single / multiple / balanced | C1 workload, separately qualified C2-C8 workloads, or a measured compromise across both; this selector is not session_slots or a numeric batch size. |
| `--focus` | balanced / ttft / decode / prefill | Measured compromise, first-token latency, decode rate, or prefill rate. |

| Exactness tier | Error class | Current admission |
| --- | --- | --- |
| exact | Original weights: official-reference arithmetic on the admitted PP THIN serial M1 scope. EXL3: reference arithmetic (EXL3: not official-exact). | GPU split PP5: the original_reference_serial_m1 recipe; GPU split TP4_PRO: holds exact; GPU split TP4_EXL3: the exl3_exact_shaping recipe; GPU split TP4_A4NX: holds exact; GPU split TP4_FITQ: holds exact; GPU split PP5_A4NX: holds exact. |
| balanced | Each GPU split composes its base (its measured route's knobs over the raw engine defaults: draft-only, and on TP4_EXL3 relaxed numerics with the BF16 wire) with the measured knob set of each selected axis value; every set is same-bits or draft-only, so balanced adds no lossy arithmetic. Exact/EXL3 contracts are unchanged. | Current-arithmetic knob sets per GPU split; scope below. |
| fast | Fast can change answers. PP5 uses --attention_pool_fp4=1 and spends the saved memory under focus=prefill. TP4_FITQ and TP4_FITQ2 add --fitq_decode_integer_sums=5 with category=code. TP4_FITQ2 adds --wide_rows=4096, --prefill_join_tail=3 and --prefill_fast_math=61 with --tp_sum_card or 49 without it. A smaller width omits the join and bit 32. Explicit options win. | Additional lossy routes are held: no admitted empirical error budget or complete paired numerical/whole-workload receipts. This hold does not prohibit identical non-lossy balanced plans. |

Each GPU split has its own table below. Original official-reference arithmetic is scoped to its
admitted serial M1 recipe. EXL3 uses the label **reference arithmetic (EXL3: not official-exact)** when
compatible forms are qualified.

- --placement picks the GPU split; without it the split is PP5, the engine default. An unset axis takes its balanced value, so a generate or serve without axis flags runs the split's all-balanced row: its base. --axes=off runs the raw engine defaults with nothing inserted.
- Original versus EXL3 is a weight-family admission condition, not a fifth preset axis. The runtime uses explicit placement or the existing PP5 default.
- Explicit low-level knobs override inserted settings; ordinary validation still refuses invalid combinations. Overrides change the measured recipe.
- All balanced choices retain current HC/current forms and add no new lossy arithmetic. A separate R component result is not a complete S official-error measurement.
- Context and sessions are the user's: the raw defaults are 1M context per session (--context_tokens=1048576) and, on serve, --session_slots=max (the most sessions of that context that fit the cards, up to the split's served bound: TP4_PRO at most 6 sessions and 1.5M session tokens; refused when none fits, the context never shrunk), and no axis set pins either (9 Nov); only the exact reference recipes keep their own geometry (one session; PP5's at 512 tokens). Startup prints how many sessions fit at the context on every serve. Concurrency=balanced adds nothing. On TP4_EXL3, concurrency=multiple's BATCH set applies on serve up to --session_slots=32 (max: the fit's count up to 32) and above it runs the concurrency=balanced row; a concurrency=balanced serve takes it where BATCH fits at least as many sessions as thin steps and 2, at max also where it fits a full step of 8 (on the elastic pool, and on the static one from 32,768 tokens on), then serves as many as BATCH fits (the command reruns once, before any weight loads). Original single-user decode is fastest on GPU split TP4_PRO at pipeline depth 2: pass --placement=tp4_pro. On PP5, concurrency=single is --rows=6 at the default depth 5 (r7c g3).
- Balanced-code selection must maximize code among feasible choices: non-code margins and no-worse default Fraser median/worst/pause comparisons require same-epoch measurements.
- The table holds one row per GPU split and full tuple. A partial selection fills each unset axis with balanced (concurrency with single under exact).
- Seven-bucket entries are targets for the recorded scope; every unlisted bucket and every missing accuracy/capacity gate remains unqualified.
- PP5 and TP4_PRO recipes yield the draft block, depth, policy and session acceptance (and TP4_PRO's rows) to category=code and focus=decode: the recipe's measured values (fixed policy 0, which is no Original CLI default) run wherever those sets give none. TP4_EXL3 sets take the CLI draft policy (fixed for one session, as a serve at the default 1M runs, where one fits: cli_fit.c single_session_defaults; rate on BATCH and for several sessions) and the BATCH core default (source/engine/cli/ DEFAULT_BATCH_CORE_ONCE, 3), so a change to those defaults changes those rows; explicit user controls still win.
- Legacy original TP4_PRO and PP5 routes existed in main7d86c45. The current table also pins newer O/HC controls to zero and therefore requires the merged main75/S parser. PP5 layouts remain single argv items with embedded spaces; generated settings use newline separators, never shell parsing. S07 cold-prefix measurements are source-scoped separately from inherited O warm results. Generate keeps its one-slot default and pipeline2; serve selects one serial TP slot or eight PP5 slots at measured depth8.
- Exactness=exact selects the split's reference recipe as a second baseline: the other three axes add nothing and concurrency must be single or unset. PP5's is the PP THIN serial M1 recipe and TP4_EXL3's the exact-shaping set (exl3_exact_shaping: exact numerics, the reference order and the FP32 wire; reference arithmetic, EXL3: not official-exact); TP4_PRO holds exact. Explicit vision remains held. Recipe arithmetic/placement overrides must retain the admitted exact values.
- Fast can add words on PP5, on TP4_FITQ with category=code and on TP4_FITQ2. The latter borrows TP4_FITQ and adds prompt settings of its own. Explicit words win.
- Retained route proposals below are metadata only: no argv is inserted from them. Each proposal names all four axes, constraints, old fallback and missing gates. An explicit low-level knob from an unintegrated branch is not thereby accepted by this binary.
- The banked PP5/session6 route remains raw-only, with its lower TTFT and numerical scope retained. No axis value enables banking.
- Each knob belongs to one axis per split (generate_axes.py refuses a second owner), except a recipe's yielded fallback: a yielded knob is set by its recipe and exactly one other axis, whose value wins where it gives one. Session acceptance and the other measured modifiers enter only after their per-split confirmation: focus=decode carries arm 1 (session acceptance 6) on PP5 (r1m) and TP4_PRO (r5s); every other Original non-exact row takes the CLI value 0. No-axis defaults and exact/EXL3 contracts are unchanged.
- --load_piece_mib (the load's read size: the PP piece and staging slot, the TP host arena's chunk) changes load time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): its measured value comes from the storage profile's load section (anemone autotune --stage=load), and the knob wins over the profile, the profile over the default (0: 16 MiB).
- --engram_io_method, --engram_io_threads, --engram_spin_us and --engram_io_pin change disk step I/O time and CPU use with the same bits. They belong to the focus axis on every split. Each value leaves them empty. A knob wins over the storage profile's enabled engram section, the section over the default. The defaults are automatic, four threads a copy for TP4_FITQ2 with row owners and two elsewhere, 200 us and pinned.
- --fitq_shared_operand_rows (FITQ's TC MoE gate/up operands, decode and prefill, once a row on a layer whose routed gate and up suh the load finds all equal, per pair on every other layer) changes time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers read it, its default 2 is automatic (the load's per-layer check; each shared row over 8 blocks in decode calls of at most 16 rows), 1 takes one block a row and 0 forces per pair.
- --fitq_layer_input_scales (a FITQ layer whose routed gate and up suh all match stores it once a card, not in each of its 768 matrices) changes a card's free memory only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers read it, and 0, every matrix its own, is the fallback.
- --fitq_decode_pointer_passes (FITQ's lane-stream decode TC MoE products at two blocks: the passes at running pointers, a loop of a constant count, two passes a turn where they fit and the column sums by dp4a) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_k_order=3 and --fitq_decode_two_blocks=1 read it, and 0 is the fallback.
- --fitq_decode_lean_items (the pointer passes' FITQ decode TC MoE products with lean items: a hi lane and its lo partner each finishing half the outputs from one 32-bit exchange a sum) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_k_order=3, --fitq_decode_two_blocks=1 and --fitq_decode_pointer_passes=1 read it, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --fitq_decode_activate_ahead (FITQ's lane-order decode TC MoE activations: the short forms' with each warp its own pair lookup and every slice's partials in flight at once, one block a multiprocessor) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_k_order 2 or 3 read it, calls of more than 74 pairs (12 rows) keep the base activations, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --fitq_prefill_form (FITQ's prefill TC MoE operands and products: 0 FP16 hi/lo planes, 1 two INT8 planes a value as the decode's I8X2, exact s32 sums) changes prefill time and the bits. It belongs to the exactness axis with every value empty: 1 is TP4_FITQ's own default (as --exl3_tc_form's), so balanced and fast run it, and 0 is the fallback; exact is held on TP4_FITQ, and a reference recipe there would keep 0. Only FITQ layers of the lane stream with shared operand rows read it; DIAG_MOE_STATS, whose sums read FP16 rows, takes 0.
- --exl3_prefill_form (a mul1 map's prefill TC MoE operands and products: 0 FP16 hi/lo planes, 1 two INT8 planes a value over weight codes rounded to a byte, exact s32 sums) changes prefill time and the bits. It belongs to the exactness axis with every value empty: 0 is the default everywhere, 1 being other bits; exact keeps 0. Only mul1 layers whose experts are one width a rank read it (--exl3_expert_rotation 0 or 3); DIAG_MOE_STATS, whose sums read FP16 rows, takes 0.
- --fitq2_fast (a FITQ 2.0 layer's experts by their fast launches: 1 a step's, 2 a chunk's, 4 a step's shared expert beside them, 8 the launches of a step of 9 rows and more, 32 a step of 8 rows by the kernels of exactly its codes or of those from five bits on, 64 a step's matrices read once for all its rows on pp5_fitq2's PRO, 128 short runs for prompt tiles on class 80, 0 the plain ones) changes time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ 2.0 layers read it, its default holds on every axis value, and 0 is the reference the fast launches are held to.
- --fitq_decode_integer_sums (FITQ's decode TC MoE gate/up sums of each scale group as exact integers on lean items of shared operand rows, finished once a group in FP64) changes decode time and the bits (precision up: one rounding of an exact sum; values 3 and 4 add the row table's gate/up form of each call with 1's and 2's bits; 5 the TensorFold port's FP32 down sums at every row (7's bits, batch-invariant), precision down; 6 to 8 one port node at every row, research: the FP32 activation, the down's slice sum rounded once to FP32 or to bf16, precision down). It belongs to the exactness axis: TP4_FITQ's fast set gives 5 with category=code alone (lossy, measured on heldout_dev_v1: KL and top-1 at noise against 0, NLL lower; end to end code +2.4 to +4.8 %, prose -7.0 to -10.7 % through draft acceptance; 14 Dec 2026); its default 0 holds on every other axis value of every split, and 0 is the fallback.
- --fitq_decode_down_stash (FITQ's decode TC MoE short lean down on the row table's forms: its partials staged through shared memory and stored in whole 16-byte stores from 8 rows on) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers at --fitq_decode_integer_sums 3 read it, calls under 8 rows keep each lane's own stores, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --fitq_decode_half_activation (FITQ's decode TC MoE short lane activations of plain and quad sums on the row table's forms: two warps an H128 block up to 4 rows) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only FITQ layers of lane tiles or the lane stream at --fitq_decode_integer_sums 3 read it, calls over 4 rows keep one warp a block, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --exl3_tc_group_combine (the decode TC MoE combine in lane groups: four (row, H128 block) tasks a block, 8 lanes a route of a task, from 8 rows) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): every TP4_EXL3 and PP5_A4NX decode TC MoE call reads it, calls under 8 rows keep a warp a route, its default 1 holds on every axis value of every split, and 0 is the fallback.
- --a4nx_decode_pointer_steps (A4NX's I8X2 decode TC MoE products: the ring steps two a turn at running pointers while their refills lie within the item) changes decode time only, with the same bits. It belongs to the focus axis on every split with every value empty (balanced, ttft, decode and prefill set nothing): only A4NX layers at --exl3_tc_form=1 read it, and 0 is the fallback.
- --decode_lane_hold (a prompt's chunk waits before its long launches while a step of the decode lane is on the card) changes when launches run, with the same bits. It belongs to the focus axis: PP5's focus=decode gives a serve 100 (beside a prompt of 53,863 tokens three decoders run at 54.3 -> 76.4 tok/s each while it is read, 67.9 -> 82.8 over their whole answers; the prompt's first token 12.30 -> 13.75 s, beside one decoder 10.57 -> 11.45 s), balanced, ttft and prefill set nothing, and so does every other split. 0 is the raw default and the fallback.
- --prefill_mixed_chunks (a short prompt's chunk takes the next rows of a long prompt beside it) changes which rows share a chunk, with the same bits. With shared chunks PP5_FITQ2 takes 2 for every focus and concurrency, including single. A PP5 serve takes 1 with balanced, ttft and decode. A prompt of 869 tokens 3 s behind one of 53,864 has its first token after 1.33 s in place of 2.50 s, and the long prompt read beside others ends 1 to 4 % later. PP5's focus=prefill gives its serve 0, for the long prompt's sake (measured on the base's R5 layout, not on focus=prefill's). A given value wins; the splits other than PP5 and PP5_FITQ2 have no shared chunks and keep their order.
- Checkpoints: every measurement, envelope and evidence string in this registry is checkpoint 1017's (DeepSeek-V4.1-Flash-1017, through v0.0.13-beta). Checkpoint 1214 is served since v0.0.14 on PP5 and TP4_FITQ with the same knob sets, measured on 1214 where an entry names it; TP4_PRO, TP4_EXL3, TP4_A4NX and PP5_A4NX are unqualified on 1214.

## GPU split tables

`--placement` picks the GPU split; without it the split is PP5, the engine default. Each selected axis
value adds its knob set to the split's base. An unset axis takes balanced, so a run without axis flags
runs the split's all-balanced row, its base. No set pins the context or the slots: the raw defaults
serve as many sessions of 1M context as fit. `--axes=off` inserts nothing. Each knob belongs to one axis
per split. Under exact, the split's reference recipe is the whole configuration. Explicit knobs win over
every set. The last three columns derive from each set's own settings (`default`: the set leaves that
knob alone).

### GPU split PP5

Weight family: original. Exact: the reference recipe `original_reference_serial_m1`, with concurrency single or unset. Base (from `original_pp_depth8` and the base's own settings, for each knob no selected set gives): `--card_order=0,1,3,4,2` `--rows=8` `--wide_rows=1024` `--prefill_cone=1` `--step_graphs=1` `--speculative=2` `--draft_positions=7` `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--draft_block=7` `--draft_sampled_block=5` `--draft_policy=2` `--draft_base_us=14430` `--draft_tail_us=1600` `--draft_row_us=1450` `--draft_round_steps=2` `--pipeline_order=diagonal` `--pipeline_arrival=front` `--prefill_prompt_chunks=1` `--decode_lane=5` `--prefix_reuse_tokens=0`. The knobs PP5's measured routes share (read from original_pp_depth8): pipeline depth, the draft policy, its costs and acceptance belong to the axes; the slots, prefix reuse, prefill order and batch are the measurement protocol's or the concurrency sets' (8 Nov). v0.0.9-beta (29 Nov 2026): the base's own settings are the balanced recipe over that route: the R5 layout (layers 8..13 and 21 on card 1, 14..20 on card 2; the PRO keeps layers 29..39, the head and the draft head, as L4), session acceptance 6 on the route's draft block (5, 5 positions) and the pipeline's diagonal order with the arrival gate on front steps; side copies and retirement by mark stay off (R5 with them: C4 0.90x of v0.0.8-alpha's release executable with the draft set). The recipe on an R&D build of the release's scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M, against v0.0.8-alpha's L4 (its release executable without the draft set): 256K 1.175x, 4x128K 1.110x, Fraser C1 1.053x, C4 1.038x, 1M 1.418x, 1M decode 12.6 ms; against v0.0.8-alpha's release executable with the draft set in the same window: C1 1.046x, C4 0.961x, and over two repeat runs C4 aggregate 0.958x, C6 aggregate 0.965x; outputs identical to v0.0.8-alpha's on 3 fixed Fraser T=0 inputs. A serve keeps runnable prompt chunks out of the decode steps (--prefill_prompt_chunks=1, v0.0.9-beta, 30 Nov 2026): on an R&D build, L4 with the draft set, PP5 at 1M with 6 serving slots, against the same build with the knob off: Fraser C4 aggregate 432.4 -> 446.7 tok/s (+3.3 %), C6 438.9 -> 463.5 (+5.6 %), C1 181.1 -> 174.1 (at noise); 3 short Fraser prompts arriving during a 262K prefill: their TTFT median/worst 55/62 s -> 5.6-6.3/6.5-6.8 s, the long prompt's 83 -> 95-102 s (it shares turns); identity 5/5 and the mixed texts identical; confirmed on R5. The draft: from 1 Dec 2026 block 5 with the cost objective and session acceptance 6 (an A/B of four drafts on the release executable: geometric mean 1.046x of v0.0.8-alpha's default; block 7 with the same policy 1.033x, code 1.163x but structured 0.926x). v0.0.15 (19 Dec 2026), checkpoint 1214: block 7 with the rate objective, costs fitted to the live round times and 1214's acceptance at every position (the sixth and seventh, past the five the draft was trained on, accept less at one confidence; the earlier structured loss priced them as the fifth): same binary, PP5 at 1M with 6 serving slots, every text identical, decode tok/s of one stream at T=0 155.8 -> 164.3 (chat 112.0 -> 116.8, code 161.5 -> 172.1, math 175.3 -> 185.5, structured 214.6 -> 240.0, tools 199.1 -> 219.8, Fraser structured 250.1 -> 244.6), at T=1 137.9 -> 139.1; six streams while all are active 482 -> 493 at T=0, 447 -> 442 at T=1. Block 5 with the rate objective gains nothing at T=0 (156.0). Requests with a temperature draft block 5 (--draft_sampled_block=5, 20 Dec 2026), with that block's own acceptance and the same costs: 48 prompts of six kinds at R5, two runs an arm, v0.0.14's draft against this, T=1: whole run, one stream 123.3 / 123.1 -> 125.2 / 125.0 tok/s, three 279.3 / 277.6 -> 280.3 / 280.4, six 319.0 / 315.8 -> 319.7 / 319.1; while all streams are active 142.3 / 142.2 -> 144.9 / 144.7, 353.5 / 353.9 -> 361.6 / 356.8, 394.6 / 385.1 -> 388.2 / 388.1; one stream by kind: chat 110.7 -> 115.4, multilingual 111.1 -> 114.9, code 156.0 -> 156.6, math 157.0 -> 156.9, structured 209.3 -> 209.5, tools 195.3 -> 194.0; every text equal. --draft_block=5 --draft_positions=5 --draft_policy=1 --draft_session_acceptance=6 gives the former draft. --draft_round_steps=2 (20 Dec 2026), 48 prompts, one stream: 135.3 -> 141.8 at T=0, 125.2 -> 130.4 at T=1; 2, 6 streams level; texts equal. --decode_lane=5 on serve (29 Dec 2026; 2 before): five users who write stories beside a cold 60K prompt 128.0 -> 222.1 tok/s, its first token 14.66 -> 20.39 s; texts equal.

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_block=7` `--draft_positions=7` | Depth 7 on PP5 at pipeline depth 8 with 8 serving slots, a development build of 8 Nov 2026 same-binary ABBA, code, identical outputs in 47 streams: with focus=decode's arm 1 (r4m) C1/C2/C4/C8 171.1/248.0/345.8/391.0 -> 190.9/251.5/366.5/417.9 tok/s (+11.55/+1.43/+5.97/+6.88 %), TTFT p50 flat; alone (r3m) +2.21/-1.74/+0.86/-1.62 %, the C2 and C8 losses inside the arms' spread (10.20/5.14 and 0.02/6.23 %). Code only: no other genre was measured. | PP5 | default | default |
| category | prose | (empty) | - | PP5 | default | default |
| category | structured | (empty) | - | PP5 | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | PP5 | - | - |
| category | balanced | (empty) | - | PP5 | default | default |
| exactness | exact | `original_reference_serial_m1` (reference recipe) | The reference recipe's evidence: see Knob values. | PP5 | 1 | 1 |
| exactness | balanced | (empty) | - | PP5 | default | default |
| exactness | fast | `--attention_pool_fp4=1`; in place of focus=prefill's `--layout`: `--layout=vision: card 0; embedding: card 0; layers 0, 10..13, 27..28: card 0; layers 14..16, 23..26: card 1; layers 4, 17..22, 29: card 2; layers 1..3, 30..34: card 3; layers 5..9, 35..39: card 4; head: card 4; draft head: card 4` | The pool's FP4 records (--attention_pool_fp4=1) keep a pool entry in 288 bytes, not 1,024, so twice the 1M sessions fit; focus=prefill's PR layout spends it in Z8's place; R5 and L4 stay (a 12-session layout was slower from C4 up, R&D build). PP5 at 1M, 2 Dec 2026, v0.0.9-beta in brackets: fast 12 sessions (6), all at once 456.8 tok/s; focus=prefill 8, 1M prefill 6,558 tok/s (4,377); concurrency=multiple 12 (6), C8 455.5 tok/s (398.5). Cells: the release notes. Measured loss: PP5 with 6 rows, R&D build of the same storage (30 Nov 2026): the 435-case golden corpus (66,409 positions) against FP16 pools dNLL +0.00029 (standard error 0.00050), top-1 595 gained and 581 lost, KL to the exact reference -0.00006 (0.00027): at noise; at 1M context the next 2,048 true tokens of five documents (8,704 positions) +0.0044 nats a token (2.1 to 2.4 standard errors, about +0.4 % perplexity), most on unseen prose and code; a 1M needle set found 5 of 5 in the highest slot. | PP5 | default | default |
| concurrency | single | `--rows=8` | r7c g3: PP5 at the default pipeline depth 5 with 8 serving slots and 6 rows, the fastest C1 decode arm in every genre (+1.5-1.6 % over g1), outputs identical (decision G). The measurement's --session_slots=8 is not inserted (9 Nov: context is the user's choice and sessions are as many as fit): the raw default --session_slots=max keeps the multi-session pipeline depth 5. From v0.0.15 the base drafts with block 7, whose step takes 8 rows: 6 rows held its drafts to block 5 (164.3 against 155.8 tok/s, the base's evidence). | PP5 | default | default |
| concurrency | multiple | `original_pp_depth8` without `--prefix_reuse`, `--session_slots`, `--draft_block`, `--draft_positions`, `--draft_policy`, `--draft_session_acceptance`, `--draft_base_us`, `--draft_tail_us`, `--draft_row_us`; yields `--layout` where another set gives them; with `--expert_scale_bits=4` on serve | PP5 at pipeline depth 8 with 8 serving slots: S10 gxf_s10_original_multiple, C1-C8 in three genres, against depth 5 in S07 (recipe original_pp_depth8). --prefix_reuse=0 pinned the measurement protocol and is dropped (r6a: no cell loses beyond spread). Its draft knobs are dropped for the base's (v0.0.15); focus=decode and focus=prefill give their layouts in place of its own. The recipe's --session_slots=8 is dropped too (9 Nov): the row serves as many sessions as fit at the context (the raw default max: 6 at 1M on v0.0.4-alpha, measured 17 Nov 2026 by a plain default serve), at pipeline depth 8; unmeasured above and below 8 until U6. serve adds --expert_scale_bits=4 (v0.0.18, same bits; this row, lease r18, 8 -> 4 bits): 6 -> 8 sessions of 1M; one stream behind 99K tokens 105.8 -> 105.1 tok/s, six 322.1 -> 324.5, a cold 99K prompt 15.96 -> 16.07 s. | PP5 | 8 (generate 2) | default |
| concurrency | balanced | (empty) | - | PP5 | default | default |
| focus | balanced | (empty) | - | PP5 | default | default |
| focus | ttft | `--prefill_lead_chunks=3` `--decode_lane=2` | The focus=ttft set (22 Dec 2026, checkpoint 1214): of prompts read at the same time the one nearest its end takes 3 chunks a turn, every other one, on serve. One executable, PP5's base (R5), 6 serving slots at 1M, cold prompts of 53,865 tokens sent at once, shared chunks on, 1 -> 3 chunks: two prompts, the first one's first token 19.3 -> 13.9 s, the mean 19.4 -> 16.8 s; four prompts 37.1 -> 22.7 s and 37.8 -> 32.9 s. The cost: with two prompts the last one's first token comes at 19.7 s, not 19.5, and both together run at 5,458 tok/s, not 5,535; with four 38.8 s, not 38.1, and 5,553 tok/s, not 5,649. First tokens and the T=0 texts beside them equal in every arm. A prompt read alone is unchanged. Measured on PP5 alone, so no other split sets it. Serve keeps --decode_lane=2 (29 Dec 2026), the base's up to v0.0.22-beta: with the base's 5 a cold prompt of 60,000 tokens beside five users who write has its first token after 20.39 s, with 2 after 14.66 s (measured on the base's row). | PP5 | default | default |
| focus | decode | `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--decode_lane_hold=100` | The focus=decode recipe (v0.0.9-beta, 29 Nov 2026): the L4 layout with the base's draft set and schedule, the draft depth cost-priced as the PP5 default is, on an R&D build of the release's scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M, outputs identical to v0.0.8-alpha's on 3 fixed Fraser T=0 inputs: against v0.0.8-alpha's L4 without the draft set 256K 1.076x, 4x128K 1.041x, Fraser C1 1.016x, C4 1.080x, 1M 1.201x, 1M decode 10.8 ms; against v0.0.8-alpha's release executable with the draft set in the same window C1 1.010x, C4 0.999x, and over two repeat runs C4 stream 0.990x / aggregate 1.007x, C6 0.991x / 0.991x. The draft set on v0.0.8-alpha's release executable (5 fixed Fraser T=0 inputs, 5/5 identical): C1 1.047x (5.14 tokens a step), prose +12.4 %, C4 stream +11.5 % / aggregate +10.1 %, C6 +8.5 % / +6.6 %. From 1 Dec 2026 the base's draft is block 5 with session acceptance 6, so focus=decode runs v0.0.8-alpha's focus=decode draft (cost-priced depth, session acceptance 6, block and positions 5) on the L4 layout: on the release executable against v0.0.8-alpha's default at 1M, 4 x 128K decode 1.15x, 1M decode 1.13x, Fraser C1 1.02x, C4 1.08x, C6 1.06x, its first token 1.01x. Serve adds --decode_lane_hold=100 (23 Dec 2026, checkpoint 1214, 6 slots at 1M, T=0, texts equal, 0 -> 100): beside a cold prompt of 53,863 tokens one decoder 56.9 -> 80.3 tok/s while it is read, three 54.3 -> 76.4 each (over their whole answers 78.1 -> 87.5 and 67.9 -> 82.8), the prompt's first token 10.57 -> 11.45 s and 12.30 -> 13.75 s; follow-ups in six conversations, on R5, 0.89 -> 1.14 s. | PP5 | default | default |
| focus | prefill | `--layout=vision: card 0; embedding: card 0; layers 0..3, 25..27: card 0; layers 8..9, 20..24: card 1; layers 14..19, 28: card 2; layers 4..7, 10..13: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--pipeline_arrival=all` `--side_copies=large` `--pipeline_retire=mark` `--prefill_mixed_chunks=0` `--decode_lane=2` | The focus=prefill recipe (v0.0.9-beta, 29 Nov 2026): the Z8 layout (layers 0..3 and 25..27 on card 0, 8..9 and 20..24 on card 1, 14..19 and 28 on card 2, 4..7 and 10..13 on card 3; the PRO keeps layers 29..39) with the arrival gate on every step, large side copies on a download and an upload stream a card and retirement by mark, over the base's draft set, on the R&D build of the shipped scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M: 256K 4,959 tok/s (1.22x v0.0.8-alpha's L4), 4x128K 4,847 (1.13x), Fraser C1 184 (1.04x), C4 395 (0.97x; 0.89x of v0.0.8-alpha's release executable with the draft set in the same window, 443), C6 439 (0.97x of that, 453), 1M 4,941 tok/s (1.60x), 1M decode 11.8 ms; outputs identical to v0.0.8-alpha's (3/3 fixed Fraser T=0 inputs). Prefill only: decode at four and six sessions pays 3-11 %. A measured alternative layout (layers 18..19 on card 1, 20 on card 2): 1M 1.69x but C1 0.95x, C4 0.87x; not taken. Serve adds --prefill_mixed_chunks=0 (22 Dec 2026, checkpoint 1214, measured on the base's R5 layout, not on this one; 6 slots at 1M, T=0, texts equal): with the base's 1 a prompt of 53,863 tokens read beside others gives its first token 1 to 4 % later (beside a conversation 10.89 -> 11.35 s). Serve keeps --decode_lane=2 (29 Dec 2026), the base's up to v0.0.22-beta: with the base's 5 a cold prompt of 60,000 tokens beside five users who write has its first token after 20.39 s, with 2 after 14.66 s (measured on the base's R5 layout, not on this one). | PP5 | default | default |

### GPU split TP4_PRO

Weight family: original. Exact: held. Base (from `original_tp_serial2`, for each knob no selected set gives): `--card_order=0,1,3,4,2` `--rows=8` `--wide_rows=1024` `--prefill_cone=1` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--draft_policy=0` `--pipeline_steps=2` `--original_wide_experts=0`. TP4_PRO's measured single-user recipe (pipeline depth 2, 1 serving slot) without its measurement-protocol pins: concurrency=single is then empty (8 Nov).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_block=7` `--draft_positions=7` | Depth 7 on TP4_PRO at pipeline depth 2 with 1 serving slot, a development build of 8 Nov 2026 same-binary ABBA, code C1, identical outputs in 5 streams: alone (r3s) 201.3 -> 210.9 tok/s (+4.80 %, TTFT p50 104.1 -> 104.4 ms); with arm 1 (r4s) 224.9 tok/s (+11.02 %, TTFT flat). With focus=decode's --rows=6 both are clamped to 5 (rows - 1), which is r5s; unclamped (r5c) the stack lost 10.2 % to r5s. Code only: no other genre was measured. | TP4_PRO | default | default |
| category | prose | (empty) | - | TP4_PRO | default | default |
| category | structured | (empty) | - | TP4_PRO | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_PRO | - | - |
| category | balanced | (empty) | - | TP4_PRO | default | default |
| exactness | exact | HELD | GPU split TP4_PRO has no reference recipe; the exact serial M1 reference runs on GPU split PP5. | TP4_PRO | - | - |
| exactness | balanced | (empty) | - | TP4_PRO | default | default |
| exactness | fast | (empty) | - | TP4_PRO | default | default |
| concurrency | single | (empty) | - | TP4_PRO | default | default |
| concurrency | multiple | HELD | GPU split TP4_PRO has no multi-session recipe: its measured recipe serves one slot. GPU split PP5 serves C2-C8. | TP4_PRO | - | - |
| concurrency | balanced | (empty) | - | TP4_PRO | default | default |
| focus | balanced | (empty) | - | TP4_PRO | default | default |
| focus | ttft | (empty) | - | TP4_PRO | default | default |
| focus | decode | `--draft_policy=1` `--draft_session_acceptance=6` `--rows=6` | Arm 1 (cost-priced draft depth, session acceptance 6) with 6 rows on TP4_PRO at pipeline depth 2 with 1 serving slot, a development build of 8 Nov 2026 same-binary ABBA r5s, C1, identical outputs in 15 streams: structured 285.1 -> 296.0 (+3.82 %), code 203.2 -> 232.3 (+14.31 %), prose 148.1 -> 153.4 (+3.54 %) tok/s; TTFT p50 +12 to +27 ms, the cost of 6 rows (r2s), so decode only. | TP4_PRO | default | default |
| focus | prefill | (empty) | - | TP4_PRO | default | default |

### GPU split TP4_EXL3

Weight family: exl3. Exact: the reference recipe `exl3_exact_shaping`, with concurrency single or unset. Base (from `thin_fixed`, for each knob no selected set gives): `--numerics=relaxed` `--tp_wire_bf16=1` `--rows=8,6` `--wide_rows=2048` `--prefill_cone=1` `--pipeline_steps=2` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--exl3_tc_moe=1` `--tp_head_mma=1` `--tp_trunk_mma=1` `--tp_ordered_wide=1` `--tp_head_shards=1` `--tp_head_stream=1` `--tp_draft_shards=1` `--draft_learned_acceptance=0` `--draft_session_acceptance=0` `--draft_base_us=12700` `--draft_tail_us=2200` `--draft_row_us=2700` `--exl3_tc_product_blocks=0` `--tp_decode_round_once=0`. TP4_EXL3's measured THIN recipe (one serving slot, pipeline depth 2, 2048-row prefill) without the knobs category and focus own and the protocol pins: concurrency=single is then empty (8 Nov).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_policy=0` | Fixed draft prices on BATCH: S10 batch_fixed against batch_adaptive gives code C1/C2/C4/C8 265.9/296.8/377.4/469.5 against 224.2/278.3/359.3/433.0 tok/s, while prose loses, so code only. On one-slot THIN policy 0 is also the CLI value. The BATCH core is left at its CLI value 3 on every BATCH tuple (isolated core 2/3 text gates: code/prose C8 +0.53/+1.12 %). | TP4_EXL3 | default | default |
| category | prose | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_EXL3 | default | default |
| category | structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_EXL3 | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_EXL3 | - | - |
| category | balanced | (empty) | - | TP4_EXL3 | default | default |
| exactness | exact | `exl3_exact_shaping` (reference recipe) | The reference recipe's evidence: see Knob values. | TP4_EXL3 | default | 1 |
| exactness | balanced | (empty) | - | TP4_EXL3 | default | default |
| exactness | fast | (empty) | - | TP4_EXL3 | default | default |
| concurrency | single | (empty) | - | TP4_EXL3 | default | default |
| concurrency | multiple | `batch_adaptive` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--prefix_reuse`, `--batch_step_us`, `--session_slots`; on serve up to `--session_slots=32` (max: the fit's count up to it; above it the concurrency=balanced row, which takes this set where the set fits as many sessions as its thin steps, and 2; at max also where the set fills its step, however many thin steps hold, on the elastic pool and, from a split's batch_kept_context on, on the static one: cli_fit.c batch_least_over_thin) | BATCH, eight serving slots, measured row/verifier menu and step prices: S10 gxf_s10_adaptive_multiple (recipe batch_adaptive). Draft policy (CLI 2 on BATCH) and the step prices belong to category (the CLI adds the step menu to a measured serve BATCH plan by itself; generate's BATCH argv takes no price on category=balanced, a known difference from the 19500 of a development build of 8 Nov 2026 accepted at the stage 3 review (D4), with no generate speed claim), layer drafting to focus; the BATCH core keeps its CLI value 3. --prefix_reuse=0 pinned the measurement protocol and is dropped. BATCH steps at most 8 sessions together and holds up to 32, which then take turns (its round table; since v0.0.19, before 8): on serve this set applies up to --session_slots=32, max (the default) taking the fit's count up to 32; above it the row runs its concurrency=balanced row, thin steps for as many sessions as fit. A concurrency=balanced serve takes this set where BATCH holds its floor (cli_fit.c batch_least_over_thin), with as many sessions as BATCH fits; startup prints how many fit. | TP4_EXL3 | 1 | default |
| concurrency | balanced | (empty) | - | TP4_EXL3 | default | default |
| focus | balanced | (empty) | - | TP4_EXL3 | default | default |
| focus | ttft | (empty) | - | TP4_EXL3 | default | default |
| focus | decode | `--tp_draft_layers=1`; needs concurrency=single/multiple/balanced | Layer drafting: S06/d71cd05 true THIN at 65536, only layers 0->1: code +12.0 %, prose +2.9 %, structured +1.6 % C1 decode, Fraser median +5.85 ms, so decode only; S10 thin_full_layers +12.15 % code. It needs the BF16 wire and draft shards of the single or multiple set. | TP4_EXL3 | default | default |
| focus | prefill | (empty) | - | TP4_EXL3 | default | default |

Fit ladders (source/models/deepseek_v41_flash/options/ds41f_splits.c): where a command's settings hold not its sessions of the context, it runs again with the first rung whose keys it does not give and whose trial plan holds them, the rung's words as the user's (cli_fit.c fit_rung_held); at --session_slots=max a concurrency=balanced serve whose thin steps hold no session takes BATCH instead where its fit oracles hold more sessions than the rung, or as many at its prompt step rows, at least 2 (cli_fit.c batch_oracle_over_rung). From the split's rung_over_context on, and with its rung_over_word at every context, thin steps that hold sessions at --session_slots=max run again too where that rung holds more of them than they do (cli_fit.c rung_weighed, fit_rung_over). On the elastic pool a BATCH that fills its step of 8 sessions, which step together, is taken over thin steps and over any rung of fewer than 12, half as many again (cli_fit.c batch_least_over_thin, batch_weighs_more). The fit ladder: `--wide_rows=1024`.

### GPU split TP4_A4NX

Weight family: exl3. Exact: held. Base (from `thin_fixed_a4nx`, for each knob no selected set gives): `--tp_wire_bf16=1` `--rows=8` `--wide_rows=2048` `--prefill_cone=1` `--pipeline_steps=2` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--exl3_tc_moe=1` `--tp_head_mma=1` `--tp_trunk_mma=1` `--tp_ordered_wide=1` `--tp_head_shards=1` `--tp_head_stream=1` `--tp_draft_shards=1` `--draft_learned_acceptance=0` `--draft_session_acceptance=0` `--draft_base_us=12700` `--draft_tail_us=2200` `--draft_row_us=2700` `--exl3_tc_product_blocks=0` `--tp_decode_round_once=0`. TP4_A4NX's thin route: TP4_EXL3's measured THIN recipe on the A4NX map with I8X2 operands (the split's own defaults), without the knobs category and focus own and the protocol pins (2 Dec 2026).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_policy=0` | As on TP4_EXL3 (its evidence there), on the A4NX map: Fixed draft prices on BATCH: S10 batch_fixed against batch_adaptive gives code C1/C2/C4/C8 265.9/296.8/377.4/469.5 against 224.2/278.3/359.3/433.0 tok/s, while prose loses, so code only. On one-slot THIN policy 0 is also the CLI value. The BATCH core is left at its CLI value 3 on every BATCH tuple (isolated core 2/3 text gates: code/prose C8 +0.53/+1.12 %). | TP4_A4NX | default | default |
| category | prose | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_A4NX | default | default |
| category | structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). | TP4_A4NX | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_A4NX | - | - |
| category | balanced | (empty) | - | TP4_A4NX | default | default |
| exactness | exact | HELD | GPU split TP4_A4NX has no reference recipe: the A4NX map is a lossy, fast map (golden 435 at R=6: top-1 93.89 %, PPL 1.0996x of exact); the exact EXL3 shaping runs on GPU split TP4_EXL3. | TP4_A4NX | - | - |
| exactness | balanced | (empty) | - | TP4_A4NX | default | default |
| exactness | fast | (empty) | - | TP4_A4NX | default | default |
| concurrency | single | (empty) | - | TP4_A4NX | default | default |
| concurrency | multiple | `batch_adaptive_a4nx` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--prefix_reuse`, `--batch_step_us`, `--session_slots`; on serve up to `--session_slots=8` (max: the fit's count up to it; above it the concurrency=balanced row, which takes this set where the set fits as many sessions as its thin steps, and 2; at max also where the set fills its step, however many thin steps hold, on the elastic pool and, from a split's batch_kept_context on, on the static one: cli_fit.c batch_least_over_thin); where the set holds fewer, its fit with `--tp_draft_layers=0` (on rows where no other value gives those knobs) | BATCH on the A4NX map (batch_adaptive_a4nx), up to 8 sessions (TP4_EXL3's holds up to 32): the concurrency=balanced default reruns with it where BATCH holds its floor (cli_fit.c batch_least_over_thin; 2 Dec 2026). Measured on the 2.2 bpw map; on the a4nx30 map (7 Dec 2026, 7a5da997) this set holds only 2 sessions at 65536 (at 1M none; one up to 303824 tokens), so its fit is tried again with the fallback knob --tp_draft_layers=0, as TP4_FITQ's: the draft stays sharded and the result card shares the batched draft's final rows. On a4nx30 that holds 8 sessions at 65536 and one at 1M (free MiB 2353/331/11193/331), the only route that serves 8 there (the thin route holds 5); at 8 sessions of 65536 (fixed Fraser T=0 nonces): C1 260.7 tok/s, 16.93 ms/step, 4.42 tokens/step; C4 aggregate 444.2 tok/s, 38.49 ms/step; C8 aggregate 563.2 tok/s, 60.95 ms/step; free MiB 2651/725/11589/725; texts identical to the old fallback form (--tp_draft_shards=0 --tp_draft_layers=0 --batch_draft_wide=1: 248.1 tok/s at 17.80 ms/step, 426.4 at 39.84, 539.7 at 63.13; free MiB 1697/881/11743/881). On the 2.2 bpw map the set alone holds 8, so the fallback is never tried there. | TP4_A4NX | 1 | default |
| concurrency | balanced | (empty) | - | TP4_A4NX | default | default |
| focus | balanced | (empty) | - | TP4_A4NX | default | default |
| focus | ttft | (empty) | - | TP4_A4NX | default | default |
| focus | decode | `--tp_draft_layers=1`; needs concurrency=single/multiple/balanced | As on TP4_EXL3 (its evidence there), on the A4NX map: Layer drafting: S06/d71cd05 true THIN at 65536, only layers 0->1: code +12.0 %, prose +2.9 %, structured +1.6 % C1 decode, Fraser median +5.85 ms, so decode only; S10 thin_full_layers +12.15 % code. It needs the BF16 wire and draft shards of the single or multiple set. | TP4_A4NX | default | default |
| focus | prefill | (empty) | - | TP4_A4NX | default | default |

### GPU split TP4_FITQ

Weight family: exl3. Exact: held. Base (from `thin_fixed_fitq` and the base's own settings, for each knob no selected set gives): `--tp_wire_bf16=1` `--rows=8,6` `--wide_rows=2048` `--prefill_cone=1` `--pipeline_steps=2` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--exl3_tc_moe=1` `--tp_head_mma=1` `--tp_trunk_mma=1` `--tp_ordered_wide=1` `--tp_head_shards=1` `--tp_head_stream=1` `--tp_draft_shards=1` `--draft_learned_acceptance=0` `--draft_session_acceptance=0` `--draft_base_us=12700` `--draft_tail_us=2200` `--draft_row_us=2700` `--exl3_tc_product_blocks=0` `--tp_decode_round_once=0` `--tp_parallel_launch=2`. TP4_FITQ's thin route (R&D, 5 Dec 2026): TP4_A4NX's thin route on a FITQ map (the FITQ codebook's tensor-core MoE, I8X2 operands by default), measured at 5f18e709: thin_fixed_fitq's evidence. Its own setting --tp_parallel_launch=2 (13 Dec 2026, at every axis value; the split table's default too): a front (prefill) step's groups from a launcher a card, a 50K first token 1.0 % sooner at 256K and 0.4 % at 1M focus=prefill with --tp_parallel_launch=1 (ABBA, texts equal), whose one-stream decode cost (0.25 to 0.4 %) t5n's trace put on four threads' decode graph launches (1.65 ms a call against 0.18 in turn), which 2 leaves in turn.

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_policy=0` | As on TP4_EXL3 (its evidence there), on the A4NX map: Fixed draft prices on BATCH: S10 batch_fixed against batch_adaptive gives code C1/C2/C4/C8 265.9/296.8/377.4/469.5 against 224.2/278.3/359.3/433.0 tok/s, while prose loses, so code only. On one-slot THIN policy 0 is also the CLI value. The BATCH core is left at its CLI value 3 on every BATCH tuple (isolated core 2/3 text gates: code/prose C8 +0.53/+1.12 %). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. | TP4_FITQ | default | default |
| category | prose | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. | TP4_FITQ | default | default |
| category | structured | `--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000`; only with concurrency=multiple | As on TP4_EXL3 (its evidence there), on the A4NX map: BATCH step prices (batch_adaptive's menu; generate's one price) with the CLI's rate policy on BATCH, as every prose and structured BATCH tuple ran before the per-split tables. Only with concurrency=multiple: THIN and the raw split have no BATCH programs to price. Per-split x3 (a development build of 8 Nov 2026, code/balanced/multiple/decode, the menu with fixed prices against none): C4 -6.57 %, C8 -6.40 % aggregate decode beyond spread, TTFT flat, outputs identical, so code keeps no menu and category=balanced holds none (where no policy is given, the CLI adds this same menu to a measured BATCH plan by itself, cli_options.c). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. | TP4_FITQ | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | TP4_FITQ | - | - |
| category | balanced | (empty) | - | TP4_FITQ | default | default |
| exactness | exact | HELD | GPU split TP4_FITQ has no reference recipe: a FITQ map is lossy (R&D; release54 at R=6: top-1 95.13 %, NLL 0.139644 against exact's 0.080001); the exact EXL3 shaping runs on GPU split TP4_EXL3. | TP4_FITQ | - | - |
| exactness | balanced | (empty) | - | TP4_FITQ | default | default |
| exactness | fast | `--fitq_decode_integer_sums=5`; only with category=code | --fitq_decode_integer_sums=5 (P4f, 14 Dec 2026): from 4 rows the TensorFold port's FP32 down sums, a call faster than the row table's down (qs16, CMP 170HX at 150 W, call medians, K2.5 / K3 us, pointer 55 against 33, value 3's form before its staged stores: r4 -1.04 / -1.94, r16 -4.71 / -4.48, r64 -12.85 / -14.50); under 4 rows the slices' stores and one FP32 rounding in the combine. A row's bits the same at every row count (qs18d). Code alone, from the release matrix's arm (L2, MIA end to end, 5 against 0 at c1 / c4 / c8, 14 Dec 2026): code +2.4 / +3.9 / +4.8 %, structured -1.1 / +1.0 / +1.0 %, prose -10.7 / -7.3 / -7.0 % (prose's draft acceptance 1.891 to 1.509 a step at c1, 1.912 to 1.494 at c4; code's and structured's the same); balanced keeps 0. Measured loss: heldout_dev_v1 at 6 rows on fitq_v3 (707,735 positions, 14 Dec 2026), paired against 0: KL to the exact reference -0.000099 (95 % [-0.000387, +0.000213]), NLL -0.001600 ([-0.002138, -0.001041]), top-1 +0.001 points ([-0.038, +0.038]). | TP4_FITQ | default | default |
| concurrency | single | (empty) | - | TP4_FITQ | default | default |
| concurrency | multiple | `batch_adaptive_fitq` without `--draft_policy`, `--batch_core_once`, `--tp_draft_layers`, `--prefix_reuse`, `--batch_step_us`, `--session_slots`; on serve up to `--session_slots=32` (max: the fit's count up to it; above it the concurrency=balanced row, which takes this set where the set fits as many sessions as its thin steps, and 2; at max also where the set fills its step, however many thin steps hold, on the elastic pool and, from a split's batch_kept_context on, on the static one: cli_fit.c batch_least_over_thin); where the set holds fewer, its fit with `--tp_draft_layers=0` (on rows where no other value gives those knobs) | BATCH (batch_adaptive_fitq, as measured on the A4NX map), up to 32 sessions open, 8 a step, as on TP4_EXL3: the concurrency=balanced default reruns with it where BATCH holds its floor (cli_fit.c batch_least_over_thin; since v0.0.19, before 8). TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set; on the FITQ map at 65536 it holds 7 sessions, so its fit is tried again with the fallback knob --tp_draft_layers=0 (7 Dec 2026; before, also --tp_draft_shards=0): the draft stays sharded and the result card shares the batched draft's final rows; --tp_draft_shards=0 restores the old fallback: batch_adaptive_fitq's evidence. Every focus keeps the recipe's decode-round cap and rounds (1024/1), also beside an explicit --wide_rows=2048: until v0.0.21 focus=decode gave 2048/1 there, a prompt's chunks beside users twice as long and so the users' pauses. | TP4_FITQ | 1 | default |
| concurrency | balanced | (empty) | - | TP4_FITQ | default | default |
| focus | balanced | (empty) | - | TP4_FITQ | default | default |
| focus | ttft | (empty) | - | TP4_FITQ | default | default |
| focus | decode | `--tp_draft_layers=1`; needs concurrency=single/multiple/balanced | As on TP4_EXL3 (its evidence there), on the A4NX map: Layer drafting: S06/d71cd05 true THIN at 65536, only layers 0->1: code +12.0 %, prose +2.9 %, structured +1.6 % C1 decode, Fraser median +5.85 ms, so decode only; S10 thin_full_layers +12.15 % code. It needs the BF16 wire and draft shards of the single or multiple set. TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's set, unmeasured on a FITQ map. Until v0.0.21 it also gave the decode-round cap at the wide rows with one decode round between a prompt's chunks; since --prefill_decode_share (20 Dec 2026) every thin serve of several sessions has both by itself, whatever its focus (cli_options.c session_defaults). Measured as t5a (14 Dec 2026: thin at 65536 x 3 slots, --wide_rows=2048, control / on / on / control): a cap equal to the wide rows never binds, so the prompts keep their chunks and bits, and a decoding stream gets its rounds between them. Beside two cold 50K prompts the decoding stream ran 2.50-2.77 tok/s against 1.43-1.69, its largest gap 0.88 s against 1.33-1.34 s and 142.6-143.7 tok/s after the reads against 141.0-141.6; every text equal (the 50K probe, the decoding stream, both prompts' answers, solo); the prompts' mean wall 26.01 s against 26.59 s, the later prompt 27.2 s against 26.6 s (wall spread 9.3 % against 0.25 %). t7c (131K, --wide_rows=1024, 13 Dec 2026): the same knobs at 1,024 rows, 5.2-5.4 tok/s against 2.8-3.1, mean wall 29.49 s against 29.50 s. | TP4_FITQ | default | default |
| focus | prefill | (empty; its own fit ladder, below) | - | TP4_FITQ | default | default |

Fit ladders (source/models/deepseek_v41_flash/options/ds41f_splits.c): where a command's settings hold not its sessions of the context, it runs again with the first rung whose keys it does not give and whose trial plan holds them, the rung's words as the user's (cli_fit.c fit_rung_held); at --session_slots=max a concurrency=balanced serve whose thin steps hold no session takes BATCH instead where its fit oracles hold more sessions than the rung, or as many at its prompt step rows, at least 2 (cli_fit.c batch_oracle_over_rung). From the split's rung_over_context on, and with its rung_over_word at every context, thin steps that hold sessions at --session_slots=max run again too where that rung holds more of them than they do (cli_fit.c rung_weighed, fit_rung_over). On the elastic pool a BATCH that fills its step of 8 sessions, which step together, is taken over thin steps and over any rung of fewer than 12, half as many again (cli_fit.c batch_least_over_thin, batch_weighs_more). The fit ladder: `--exl3_expert_rotation=3` (another TP sum order: never under exact), then `--exl3_expert_rotation=3 --wide_rows=1024 --tp_router_gather_rows=512` (another TP sum order: never under exact), then `--wide_rows=1024 --tp_router_gather_rows=512`, then `--wide_rows=1024`, then `--wide_rows=512`, then `--wide_rows=1024 --tp_replicated_embedding=0`, then `--wide_rows=512 --tp_replicated_embedding=0`, then `--wide_rows=1024 --tp_draft_layers=0`, then `--wide_rows=1024 --tp_replicated_embedding=0 --tp_draft_layers=0`, then `--wide_rows=512 --tp_draft_layers=0`, then `--wide_rows=512 --tp_replicated_embedding=0 --tp_draft_layers=0`; focus=prefill's: `--exl3_expert_rotation=3` (another TP sum order: never under exact), then `--exl3_expert_rotation=3 --wide_rows=1024 --tp_router_gather_rows=512` (another TP sum order: never under exact), then `--wide_rows=1024 --tp_router_gather_rows=512`, then `--wide_rows=1024`, then `--wide_rows=1024 --tp_replicated_embedding=0`, then `--wide_rows=512`, then `--wide_rows=512 --tp_replicated_embedding=0`, then `--wide_rows=1024 --tp_draft_layers=0`, then `--wide_rows=1024 --tp_replicated_embedding=0 --tp_draft_layers=0`, then `--wide_rows=512 --tp_draft_layers=0`, then `--wide_rows=512 --tp_replicated_embedding=0 --tp_draft_layers=0`; a BATCH serve's: `--tp_draft_layers=0`, then `--tp_draft_layers=0 --tp_replicated_embedding=0`.

### GPU split PP5_A4NX

Weight family: exl3. Exact: held. Base (from `original_pp_depth8_a4nx` and the base's own settings, for each knob no selected set gives): `--card_order=0,1,3,4,2` `--rows=8` `--wide_rows=1024` `--prefill_cone=1` `--step_graphs=1` `--speculative=2` `--draft_positions=5` `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--draft_session_acceptance=6` `--pipeline_order=diagonal` `--pipeline_arrival=front` `--prefill_prompt_chunks=1` `--prefix_reuse_tokens=0`. PP5_A4NX's base: PP5's (its route, exclusions and the R5 layout with the PRO keeping layers 29..39, the head and the draft head) over the hybrid map whose original_layers are 29..39, with I8X2 operands (the split's own default), 2 Dec 2026. the PP5_A4NX hybrid map (the CMPs' layers' routed experts from codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c, the PRO's layers 29..39 in the original format; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), the PRO, attention and shared experts PP5's own arithmetic; lossy against PP5 on A4NX layers: the A4NX map on TP4 (v010-a4nx P4, golden 435 at R=6, full reference): top-1 93.89 %, PPL 1.0996x of exact; PP5_A4NX's own golden capture is pending (v010-pp5a4nx).

| Axis | Value | Knob set | Evidence | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- | --- | --- | --- |
| category | code | `--draft_block=7` `--draft_positions=7` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: Depth 7 on PP5 at pipeline depth 8 with 8 serving slots, a development build of 8 Nov 2026 same-binary ABBA, code, identical outputs in 47 streams: with focus=decode's arm 1 (r4m) C1/C2/C4/C8 171.1/248.0/345.8/391.0 -> 190.9/251.5/366.5/417.9 tok/s (+11.55/+1.43/+5.97/+6.88 %), TTFT p50 flat; alone (r3m) +2.21/-1.74/+0.86/-1.62 %, the C2 and C8 losses inside the arms' spread (10.20/5.14 and 0.02/6.23 %). Code only: no other genre was measured. | PP5_A4NX | default | default |
| category | prose | (empty) | - | PP5_A4NX | default | default |
| category | structured | (empty) | - | PP5_A4NX | default | default |
| category | vision | HELD | Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence. | PP5_A4NX | - | - |
| category | balanced | (empty) | - | PP5_A4NX | default | default |
| exactness | exact | HELD | GPU split PP5_A4NX has no reference recipe: the A4NX map of its CMP layers is a lossy, fast map (on TP4, golden 435 at R=6: top-1 93.89 %, PPL 1.0996x of exact); the exact reference runs on GPU split PP5. | PP5_A4NX | - | - |
| exactness | balanced | (empty) | - | PP5_A4NX | default | default |
| exactness | fast | (empty) | - | PP5_A4NX | default | default |
| concurrency | single | `--rows=6` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: r7c g3: PP5 at the default pipeline depth 5 with 8 serving slots and 6 rows, the fastest C1 decode arm in every genre (+1.5-1.6 % over g1), outputs identical (decision G). The measurement's --session_slots=8 is not inserted (9 Nov: context is the user's choice and sessions are as many as fit): the raw default --session_slots=max keeps the multi-session pipeline depth 5. | PP5_A4NX | default | default |
| concurrency | multiple | `original_pp_depth8_a4nx` without `--prefix_reuse`, `--session_slots`; yields `--draft_block`, `--draft_positions`, `--draft_policy`, `--draft_session_acceptance`, `--layout` where another set gives them | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: PP5 at pipeline depth 8 with 8 serving slots: S10 gxf_s10_original_multiple, C1-C8 in three genres, against depth 5 in S07 (recipe original_pp_depth8). --prefix_reuse=0 pinned the measurement protocol and is dropped (r6a: no cell loses beyond spread). The recipe yields its draft block, depth, policy and session acceptance (block 5, depth 5, fixed policy 0, acceptance 0) to category=code and focus=decode: its measured values run wherever those sets give none. The fixed policy is no CLI default (the Original placements default to the cost-priced depth), so a dropped policy would change every other row. The recipe's --session_slots=8 is dropped too (9 Nov): the row serves as many sessions as fit at the context (the raw default max: 6 at 1M on v0.0.4-alpha, measured 17 Nov 2026 by a plain default serve), at pipeline depth 8; unmeasured above and below 8 until U6. | PP5_A4NX | 8 (generate 2) | default |
| concurrency | balanced | (empty) | - | PP5_A4NX | default | default |
| focus | balanced | (empty) | - | PP5_A4NX | default | default |
| focus | ttft | (empty) | - | PP5_A4NX | default | default |
| focus | decode | `--draft_policy=1` `--draft_session_acceptance=6` `--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: The focus=decode recipe (v0.0.9-beta, 29 Nov 2026): the L4 layout with the base's draft set and schedule, the draft depth cost-priced as the PP5 default is, on an R&D build of the release's scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M, outputs identical to v0.0.8-alpha's on 3 fixed Fraser T=0 inputs: against v0.0.8-alpha's L4 without the draft set 256K 1.076x, 4x128K 1.041x, Fraser C1 1.016x, C4 1.080x, 1M 1.201x, 1M decode 10.8 ms; against v0.0.8-alpha's release executable with the draft set in the same window C1 1.010x, C4 0.999x, and over two repeat runs C4 stream 0.990x / aggregate 1.007x, C6 0.991x / 0.991x. The draft set on v0.0.8-alpha's release executable (5 fixed Fraser T=0 inputs, 5/5 identical): C1 1.047x (5.14 tokens a step), prose +12.4 %, C4 stream +11.5 % / aggregate +10.1 %, C6 +8.5 % / +6.6 %. Earlier: Arm 1 (cost-priced draft depth, session acceptance 6) on PP5 at pipeline depth 8 with 8 serving slots, a development build of 8 Nov 2026 same-binary ABBA r1m, identical outputs in 141 streams, TTFT unchanged: code C1/C2/C4/C8 +4.69/+8.87/+1.74/+2.44 %, prose +3.83/+3.32/+1.72/+1.74 %, structured +0.13/-0.58/-0.05/-0.10 % (within spread). Decode only: the same-binary rule takes the faster identical path. From 1 Dec 2026 the base's draft is block 5 with session acceptance 6, so focus=decode runs v0.0.8-alpha's focus=decode draft (cost-priced depth, session acceptance 6, block and positions 5) on the L4 layout: on the release executable against v0.0.8-alpha's default at 1M, 4 x 128K decode 1.15x, 1M decode 1.13x, Fraser C1 1.02x, C4 1.08x, C6 1.06x, its first token 1.01x. | PP5_A4NX | default | default |
| focus | prefill | `--layout=vision: card 0; embedding: card 0; layers 0..3, 25..27: card 0; layers 8..9, 20..24: card 1; layers 14..19, 28: card 2; layers 4..7, 10..13: card 3; layers 29..39: card 4; head: card 4; draft head: card 4` `--pipeline_arrival=all` `--side_copies=large` `--pipeline_retire=mark` | As on PP5 (its evidence there), on the PP5_A4NX hybrid map: The focus=prefill recipe (v0.0.9-beta, 29 Nov 2026): the Z8 layout (layers 0..3 and 25..27 on card 0, 8..9 and 20..24 on card 1, 14..19 and 28 on card 2, 4..7 and 10..13 on card 3; the PRO keeps layers 29..39) with the arrival gate on every step, large side copies on a download and an upload stream a card and retirement by mark, over the base's draft set, on the R&D build of the shipped scheduling and index scan, PP5 at pipeline depth 5 with 6 serving slots at 1M: 256K 4,959 tok/s (1.22x v0.0.8-alpha's L4), 4x128K 4,847 (1.13x), Fraser C1 184 (1.04x), C4 395 (0.97x; 0.89x of v0.0.8-alpha's release executable with the draft set in the same window, 443), C6 439 (0.97x of that, 453), 1M 4,941 tok/s (1.60x), 1M decode 11.8 ms; outputs identical to v0.0.8-alpha's (3/3 fixed Fraser T=0 inputs). Prefill only: decode at four and six sessions pays 3-11 %. A measured alternative layout (layers 18..19 on card 1, 20 on card 2): 1M 1.69x but C1 0.95x, C4 0.87x; not taken. | PP5_A4NX | default | default |


## Retained route proposals

These records are held metadata, never executable resolver settings. Tuple order is
category / exactness / concurrency / focus; listed values are proposals requiring the stated gates.

### pp5_head_lease

Family: original. Proposed: `code,prose,structured / balanced,fast / single / decode`.

Branch control: `original_head_offload=1`. Old fallback: `original_head_offload=0; native PRO head`.

Native PP5, original 8/7/7/7/11 layer map, native PRO norm/sampler/draft; text; measured short-context DSpark recipe.

HOLD: Retained without a new native run: prior C1 benefit is no better than banked, with larger C4/C8 losses. No active mapping.

### pp5_eight_layers

Family: original. Proposed: `code,prose,structured / fast / multiple / decode`.

Branch control: `layout=8/8/8/8/8`. Old fallback: `layout=8/7/7/7/11`.

Native PP5 PRO layers change; C1 regressions exclude single; measured additional certain-token error excludes balanced/exact.

HOLD: Parked after paired C1/C2 regressions and changed outputs. Earlier one-pass C4/C8 gains do not justify the fast-only precision tradeoff; no selectable tuple.

### pp5_head_mask

Family: original. Proposed: `code,prose,structured / balanced,fast / single,multiple / decode`.

Branch control: `original_head_offload=2 original_head_stream_mask=1`. Old fallback: `original_head_stream_mask=0`.

Requires unintegrated banked head; stored-row masks; synthetic/component timing and native short smoke do not establish model-vector or native speed qualification.

HOLD: Forced actual THIN2/THIN8 full vectors, NLL/PPL/top agreement, canonical state and outputs; paired native C1 versus C2-C8 including real overlap.

### pp5_queue_ahead

Family: original. Proposed: `code,prose,structured / balanced,fast / single,multiple / decode`.

Branch control: `pipeline_queue_ahead=1`. Old fallback: `pipeline_queue_ahead=0`.

Native PP5 coordinator; bounded numerical/output evidence; measured speed is flat/noise.

HOLD: Convincing paired gain in a specialized tuple, objective cross-effects and relevant speculative/concurrent state gates.

### pp5_prefill_cadence

Family: original. Proposed: `code,prose,structured / balanced,fast / multiple / ttft,prefill`.

Branch control: `prefill_decode_every>0 with prefill_order=0`. Old fallback: `prefill_decode_every=0`.

Round-robin prompt chunks, independent decoder owners; source/host fixture only.

HOLD: Native overlapping prefills and decoder fairness; full-vector/state/output gates; paired TTFT/decode/prefill and C2-C8 performance.

### tp_round_once

Family: exl3. Proposed: `code,prose,structured / balanced,fast / single,multiple / decode`.

Branch control: `tp_decode_round_once=1`. Old fallback: `tp_decode_round_once=0`.

BF16 partials summed in rank-order FP32 then one rounding; different canonical values; measured serving regressions.

HOLD: No selectable tuple: full-vocabulary quality and a useful specialized speed tradeoff remain unqualified.

### tp_prompt_chunks

Family: exl3. Proposed: `code,prose,structured / balanced,fast / multiple / decode,ttft`.

Branch control: `prefill_prompt_chunks=1 prefill_first=0 prefill_order=0`. Old fallback: `prefill_prompt_chunks=0`.

Explicit raw launch guard; scoped mixed-output evidence only; cold BATCH composition and solo golden are distinct.

HOLD: Independent full-logit/NLL/PPL/state qualification, current-source paired objective effects; no strict-exact claim for EXL3.

### prefix_fork

Family: exl3. Proposed: `code,prose,structured / balanced,fast / multiple / ttft`.

Branch control: `session_fork=1 prefill_prefix_stable=1`. Old fallback: `session_fork=0; cold prefill`.

Same authenticated owner, generation/lease checks and native-qualified stable prefix form; no cross-user reuse.

HOLD: Current-source complete recipe and mixed traffic qualification; no arbitrary extension, legacy-form or original exact admission.


## Route parameters

Each route is described by three separate parameters, derived from its settings: the GPU split
(`--placement`: TP4_PRO is tensor parallel across the four CMP 170HX with the RTX PRO 6000 as a pipeline
stage, PP5 the five GPUs in pipeline, TP4_EXL3 tensor parallel across the four CMP 170HX), the pipeline
depth (`--pipeline_steps`: the steps in flight) and the serving slots (`--session_slots`). A generate value
that differs from the serve value follows in parentheses.

| Route | GPU split (`--placement`) | Pipeline depth (`--pipeline_steps`) | Serving slots (`--session_slots`) |
| --- | --- | --- | --- |
| `batch_fixed` | TP4_EXL3 | 1 | 8 |
| `batch_adaptive` | TP4_EXL3 | 1 | 8 |
| `batch_session` | TP4_EXL3 | 1 | 8 |
| `thin_fixed` | TP4_EXL3 | 2 | 1 |
| `batch_compromise` | TP4_EXL3 | 1 | 8 |
| `original_tp_serial2` | TP4_PRO | 2 | 1 |
| `original_pp_depth8` | PP5 | 8 (generate 2) | 8 |
| `original_pp_depth5` | PP5 | 5 (generate 2) | 8 |
| `thin_full_layers` | TP4_EXL3 | 2 | 1 |
| `original_reference_serial_m1` | PP5 | 1 | 1 |
| `original_pp_banked_single` | PP5 | 5 (generate 1) | 8 |
| `original_pp_session6` | PP5 | 5 (generate 1) | 8 |
| `original_pp_ttft10` | PP5 | 5 (generate 1) | 8 |
| `original_pp_structured0` | PP5 | 5 (generate 1) | 8 |
| `engram_disk_held` | default | default | default |
| `exl3_exact_shaping` | TP4_EXL3 | default | 1 |
| `thin_fixed_a4nx` | TP4_A4NX | 2 | 1 |
| `thin_fixed_fitq` | TP4_FITQ | 2 | 1 |
| `batch_adaptive_a4nx` | TP4_A4NX | 1 | 8 |
| `batch_adaptive_fitq` | TP4_FITQ | 1 | 8 |
| `original_pp_depth8_a4nx` | PP5_A4NX | 8 (generate 2) | 8 |

## Knob values

### batch_fixed

Full-depth code-first BATCH with the merged pool/deferred-slot core3; cold identity and current-source serving qualification are mandatory.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--draft_policy=0
--batch_core_once=3
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--draft_policy=0
--batch_core_once=3
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured frozen S10/e4c188e (base5029986), ordinary binary8d9b8b05, context65536/eight slots/four CMPs180W. C1 per stream; C2/C4/C8 aggregate. code C1/C2/C4/C8 265.854/296.834/377.388/469.537 tok/s. prose C1/C2/C4/C8 163.711/217.742/291.146/382.997 tok/s. structured C1/C2/C4/C8 339.241/452.462/613.633/787.722 tok/s. Fraser median/worst ms: C1 1579.20/1585.00; C4 4140.55/6846.50; C8 7763.70/14601.50; ten/three/three batches. Warm-short/all-short max SSE content gaps 0.480538/0.488661s; sampled native decode/prefill progress in both warm repetitions. These are not native token clocks or an isolated GPU pause. Minimum CMP free at readiness 425MiB. Full selected8/256 references and141 MiaAI request/text/native-count/finish signatures pass;35 M identities pass. Observed post-window device/cap restoration and full artifact/source closure pass. Own one-CPU low-priority build10:07:10-10:20:44 overlaps MiaAI and most M; Fraser begins after it. Sequential observations; no isolated causal or global-optimum claim. Cold prefill, full mixed traffic and1M work were not requested. No bounded-balanced admission or current-main default comparison follows from this window. Current S10 full-vocabulary/reference distance and PPL are unmeasured; the S06 cached-eight diagnostic remains separately sourced. Current HC/forms, no added lossy arithmetic; not official-exact. Source: evidence/gxf_s10_fixed_multiple_strict_s10_v1.json. Current raw 39980 control (not a selected axis): code C1/C2/C4/C8 239.200/284.234/388.513/438.798tok/s; prose C1/C2/C4/C8 169.926/258.172/373.774/446.555tok/s; structured C1/C2/C4/C8 340.663/453.337/613.833/791.158tok/s; Fraser C1/C4/C8 median/worst1578.10/1583.40,4110.05/6752.30,7620.10/14295.10ms; warm-short SSE max0.469012s. Code dominates the old adaptive/session control in all four cells; prose/structured stay within90% of observed best. This is not an independently proven zero-regression comparison or all-balanced admission. N build36 overlaps part of this control Fraser; no isolated causal inference. Source:evidence of the control matrix strict xf18 run of 5 Nov 2026. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries). Serve's prefill order is shortest with concurrent short tails (--prefill_order=3) since 1 Dec 2026: shortest-remaining-prompt order (2) prefilled eight equal donor prompts one at a time and cost C8 aggregate decode 11 % (v0.0.9-beta release executable, 65,536 x 8, 150 W: 774-776 against 868-870 tok/s, C1 equal); round-robin order (0, the 6 Nov BATCH argv's) gave the C8 back but held three short Fraser prompts behind a 52,905-token prefill (first token 11.6 s median, 15.5 s worst, against 1.8 / 1.9 s); order 3 keeps both (C8 868.4-869.7, the short prompts 1.82-1.88 / 1.94-2.00 s), texts identical.

### batch_adaptive

BATCH with the measured row/verifier menu and adaptive draft prices.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured frozen S10/e4c188e (base5029986), ordinary binary8d9b8b05, context65536/eight slots/four CMPs180W. C1 per stream; C2/C4/C8 aggregate. code C1/C2/C4/C8 224.170/278.327/359.324/432.990 tok/s. prose C1/C2/C4/C8 167.648/274.233/361.298/450.231 tok/s. structured C1/C2/C4/C8 338.899/451.601/611.101/787.726 tok/s. Fraser median/worst ms: C1 1580.00/1586.60; C4 4105.00/6731.10; C8 7622.45/14307.60; ten/three/three batches. Warm-short/all-short max SSE content gaps 0.473398/0.483963s; sampled native decode/prefill progress in both warm repetitions. These are not native token clocks or an isolated GPU pause. Minimum CMP free at readiness 423MiB. Full selected8/256 references and141 MiaAI request/text/native-count/finish signatures pass;35 M identities pass. Observed post-window device/cap restoration and full artifact/source closure pass. Own one-CPU startup checks10:28:35-10:28:45 overlap MiaAI; M/Fraser follow later. Sequential observations; no isolated causal or global-optimum claim. Cold prefill, full mixed traffic and1M work were not requested. No bounded-balanced admission or current-main default comparison follows from this window. Current S10 full-vocabulary/reference distance and PPL are unmeasured; the S06 cached-eight diagnostic remains separately sourced. Current HC/forms, no added lossy arithmetic; not official-exact. Source: evidence/gxf_s10_adaptive_multiple_strict_s10_v1.json. Current raw 39980 control (not a selected axis): code C1/C2/C4/C8 239.200/284.234/388.513/438.798tok/s; prose C1/C2/C4/C8 169.926/258.172/373.774/446.555tok/s; structured C1/C2/C4/C8 340.663/453.337/613.833/791.158tok/s; Fraser C1/C4/C8 median/worst1578.10/1583.40,4110.05/6752.30,7620.10/14295.10ms; warm-short SSE max0.469012s. Code dominates the old adaptive/session control in all four cells; prose/structured stay within90% of observed best. This is not an independently proven zero-regression comparison or all-balanced admission. N build36 overlaps part of this control Fraser; no isolated causal inference. Source:evidence of the control matrix strict xf18 run of 5 Nov 2026. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries). Serve's prefill order is shortest with concurrent short tails (--prefill_order=3) since 1 Dec 2026: shortest-remaining-prompt order (2) prefilled eight equal donor prompts one at a time and cost C8 aggregate decode 11 % (v0.0.9-beta release executable, 65,536 x 8, 150 W: 774-776 against 868-870 tok/s, C1 equal); round-robin order (0, the 6 Nov BATCH argv's) gave the C8 back but held three short Fraser prompts behind a 52,905-token prefill (first token 11.6 s median, 15.5 s worst, against 1.8 / 1.9 s); order 3 keeps both (C8 868.4-869.7, the short prompts 1.82-1.88 / 1.94-2.00 s), texts identical.

### batch_session

BATCH with session acceptance mode 5 and tied plan cuts.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--draft_session_acceptance=5
--batch_plan_ties=1
--batch_core_once=2
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--draft_session_acceptance=5
--batch_plan_ties=1
--batch_core_once=2
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured frozen S10/e4c188e (base5029986), ordinary binary8d9b8b05, context65536/eight slots/four CMPs180W. C1 per stream; C2/C4/C8 aggregate. code C1/C2/C4/C8 227.868/283.425/369.675/433.150 tok/s. prose C1/C2/C4/C8 168.169/273.004/377.822/489.290 tok/s. structured C1/C2/C4/C8 339.781/451.463/612.148/787.766 tok/s. Fraser median/worst ms: C1 1578.35/1584.90; C4 4116.50/6760.10; C8 7628.85/14294.90; ten/three/three batches. Warm-short/all-short max SSE content gaps 0.473932/0.483005s; sampled native decode/prefill progress in both warm repetitions. These are not native token clocks or an isolated GPU pause. Minimum CMP free at readiness 423MiB. Full selected8/256 references and141 MiaAI request/text/native-count/finish signatures pass;35 M identities pass. Observed post-window device/cap restoration and full artifact/source closure pass. No own C build or host-test overlap. Sequential observations; no isolated causal or global-optimum claim. Cold prefill, full mixed traffic and1M work were not requested. No bounded-balanced admission or current-main default comparison follows from this window. Current S10 full-vocabulary/reference distance and PPL are unmeasured; the S06 cached-eight diagnostic remains separately sourced. Current HC/forms, no added lossy arithmetic; not official-exact. Source: evidence/gxf_s10_session_multiple_strict_s10_v1.json. Current raw 39980 control (not a selected axis): code C1/C2/C4/C8 239.200/284.234/388.513/438.798tok/s; prose C1/C2/C4/C8 169.926/258.172/373.774/446.555tok/s; structured C1/C2/C4/C8 340.663/453.337/613.833/791.158tok/s; Fraser C1/C4/C8 median/worst1578.10/1583.40,4110.05/6752.30,7620.10/14295.10ms; warm-short SSE max0.469012s. Code dominates the old adaptive/session control in all four cells; prose/structured stay within90% of observed best. This is not an independently proven zero-regression comparison or all-balanced admission. N build36 overlaps part of this control Fraser; no isolated causal inference. Source:evidence of the control matrix strict xf18 run of 5 Nov 2026. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries). Serve's prefill order is shortest with concurrent short tails (--prefill_order=3) since 1 Dec 2026: shortest-remaining-prompt order (2) prefilled eight equal donor prompts one at a time and cost C8 aggregate decode 11 % (v0.0.9-beta release executable, 65,536 x 8, 150 W: 774-776 against 868-870 tok/s, C1 equal); round-robin order (0, the 6 Nov BATCH argv's) gave the C8 back but held three short Fraser prompts behind a 52,905-token prefill (first token 11.6 s median, 15.5 s worst, against 1.8 / 1.9 s); order 3 keeps both (C8 868.4-869.7, the short prompts 1.82-1.88 / 1.94-2.00 s), texts identical.

### thin_fixed

THIN with fixed full draft depth five, one serving slot and 2048-row prefill. Canonical sharded THIN head and draft-head strategy.

GPU split: TP4_EXL3. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Measured frozen S10/e4c188e, ordinary binary8d9b8b05, context65536/one true-THIN slot, wide2048/pipeline2/tp_draft_layers0, four CMPs180W. C1 code 230.347tok/s. C1 prose 158.591tok/s. C1 structured 332.793tok/s. Fraser10cold median/worst 1381.35/1390.70ms; cold prefill9 median 3904tok/s, allcached0; minimum CMP free 3181MiB. Full selected8/256 references,15 MiaAI signatures,source/artifact closure and observed cap restoration pass. No own C build/test overlap. C2-C8, mixed, pause and full1M work unmeasured by this window. Separate S10 one1M-slot allocation/short window: C1 code 229.339, prose 157.465, structured 327.399tok/s; 15MiB minimum free, both2048/1024 mc_check2 pairs pass. Allocation/short work only, no full1M/pi proof; context1048576 is a raw override, never inserted by this axis. Source:evidence/gxf_s10_single_1m_strict_s10_v1.json. Current HC/forms, no added lossy arithmetic; not official-exact. Current full-vocabulary reference distance, corpusPPL and all-width bit equality unmeasured. Historical S06 eight-position numerics remain in the source registry. Source:evidence/gxf_s10_single_layers0_strict_xf18_v1.json. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries).

### batch_compromise

Qualification candidate: BATCH with 2048-row cold prefill and the current 1024-row active-prefill cap.

GPU split: TP4_EXL3. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Measured S05 gxf_s05_mix2048: both full8/256 generate files equal the frozen BATCH family controls (30K24b0b22314d2, Fraserf49e8badff47). Eight-slot/65536-token serve fails the model memory planner before readiness; no serving rates, TTFT, pauses or memory-ready values are measured. The source candidate is held. This is a resource refusal, not a numerical mismatch. Source: the GNmac port's evidence of the S05 2048-token mix, 5 Nov 2026.

### original_tp_serial2

Original-weight native PRO tail with the existing serial four-CMP prefix, two pipeline steps and one serving slot.

GPU split: TP4_PRO. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_pro
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=tp4_pro
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Measured frozen S10/e4c188e (base5029986), ordinary binary 8d9b8b05. Original pack, native PRO and four CMPs at 180 W, context 65536, 1 slot(s), prefix reuse off. C1 rates are per stream; C2/C4/C8 rates are aggregates. code C1/C2/C4/C8: 207.123/unmeasured/unmeasured/unmeasured tok/s. MiaAI median TTFT: 100.60/unmeasured/unmeasured/unmeasured ms (small decode prompts, not Fraser). prose C1/C2/C4/C8: 150.795/unmeasured/unmeasured/unmeasured tok/s. MiaAI median TTFT: 78.95/unmeasured/unmeasured/unmeasured ms (small decode prompts, not Fraser). structured C1/C2/C4/C8: 288.582/unmeasured/unmeasured/unmeasured tok/s. MiaAI median TTFT: 73.30/unmeasured/unmeasured/unmeasured ms (small decode prompts, not Fraser). Full selected 8/256 records and 15 MiaAI request/text/native-count/finish signatures pass. Minimum CMP free at readiness: 5503 MiB. Startup expansion, artifact/source pins, original-pack stat and device/cap restoration pass. Five C1 batches and three batches at each requested C2/C4/C8 cell. No own C-build/host-test overlap. Sequential observations, no causal or global-optimum claim. Cold prefill, Fraser, mixed traffic, long-prefill pauses, 1M fit and full-context work were not requested. Current HC/current forms; no added lossy arithmetic, not official-exact. Source: evidence/gxf_s10_original_single_strict_s10_v1.json. Historical original numerical diagnostic, O xo03/xo16: eight aligned cached-one teacher inputs, 1,034,240 F32 logits. PP5 and TP4_PRO captures are equal; against R original parent PRO2 with unchanged sparse core CMP0, mean/max KL 0.0407172/0.144973 nats, raw RMS/max 0.568391/4.276049, teacher top1 8/8. Source75 baseline replay preserves those captures. Not untouched all-PRO, corpus PPL, generated agreement or current-S10 full-vocabulary distance. See evidence/xo16_serial_reference_distance_v1.json and R&D logs (5 Nov 2026 09:26). Same-binary C1 route comparison also qualifies balanced-category single/decode: TP4_PRO at pipeline depth 2 with 1 serving slot (session0) beats banked PP5/session6 in all three genres with identical full outputs. TP versus banked structured284.74/250.51, code203.40/193.00, prose148.02/131.28tok/s. Banked has lower TTFT, so this decision is decode-only. Session6 on that TP4_PRO route is flat within repeat spread and is not selected.

### original_pp_depth8

Original-weight PP5 placement at measured depth8 for all supported multiple-user decode categories; eight serving slots.

GPU split: PP5. Pipeline depth: 8 (generate 2). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=8
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Measured frozen S10/e4c188e (base5029986), ordinary binary 8d9b8b05. Original pack, native PRO and four CMPs at 180 W, context 65536, 8 slot(s), prefix reuse off. C1 rates are per stream; C2/C4/C8 rates are aggregates. code C1/C2/C4/C8: 171.738/250.459/347.808/406.960 tok/s. MiaAI median TTFT: 52.09/80.32/141.81/270.50 ms (small decode prompts, not Fraser). prose C1/C2/C4/C8: 125.831/245.219/404.221/408.524 tok/s. MiaAI median TTFT: 43.18/72.21/122.19/223.41 ms (small decode prompts, not Fraser). structured C1/C2/C4/C8: 248.989/472.013/763.691/783.115 tok/s. MiaAI median TTFT: 41.95/64.10/109.81/190.95 ms (small decode prompts, not Fraser). Full selected 8/256 records and 141 MiaAI request/text/native-count/finish signatures pass. Non-speculative 8/256 controls also pass. Minimum CMP free at readiness: 3253 MiB. Startup expansion, artifact/source pins, original-pack stat and device/cap restoration pass. Five C1 batches and three batches at each requested C2/C4/C8 cell. No own C-build/host-test overlap. Sequential observations, no causal or global-optimum claim. Cold prefill, Fraser, mixed traffic, long-prefill pauses, 1M fit and full-context work were not requested. Current HC/current forms; no added lossy arithmetic, not official-exact. Source: evidence/gxf_s10_original_multiple_strict_s10_v1.json. Historical original numerical diagnostic, O xo03/xo16: eight aligned cached-one teacher inputs, 1,034,240 F32 logits. PP5 and TP4_PRO captures are equal; against R original parent PRO2 with unchanged sparse core CMP0, mean/max KL 0.0407172/0.144973 nats, raw RMS/max 0.568391/4.276049, teacher top1 8/8. Source75 baseline replay preserves those captures. Not untouched all-PRO, corpus PPL, generated agreement or current-S10 full-vocabulary distance. See evidence/xo16_serial_reference_distance_v1.json and R&D logs (5 Nov 2026 09:26).

### original_pp_depth5

Original-weight PP5 placement, five pipeline steps and eight serving slots for multiple-user prose/structured decode.

GPU split: PP5. Pipeline depth: 5 (generate 2). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=5
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Measured gxf_s07_original_other_multiple on S07/source7a066f2, original packed weights, native PRO and four CMPs at180W; prefix_reuse0, context65536, 8 slots. C1 is per stream; C2/C4/C8 are aggregate. code C1/C2/C4/C8 171.69/225.38/348.57/388.56tok/s. prose C1/C2/C4/C8 125.79/244.86/403.40/406.76tok/s. structured C1/C2/C4/C8 249.23/471.77/762.82/780.20tok/s. Full selected8/256 control records agree; MiaAI request/text/native-count/finish 141/141 agree. Minimum CMP free memory at readiness 3202MiB. Fraser TTFT, cold prefill, pauses, mixed traffic, 1M work and the balanced envelope were not measured in this window. This is current arithmetic, not official-exact. First window's initial30s overlapped S's CPU build, which finished05:21:59; later windows did not overlap that build. Source: evidence/s07_original_axes_summary_v1.json and evidence/gxf_s07_original_other_multiple.

### thin_full_layers

Single-user code decode: full fixed draft depth five with layer drafting enabled.

GPU split: TP4_EXL3. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_exl3
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Measured frozen S10/e4c188e, ordinary binary8d9b8b05, context65536/one true-THIN slot, wide2048/pipeline2/tp_draft_layers1, four CMPs180W. C1 code 258.344tok/s. C1 prose 163.744tok/s. C1 structured 338.442tok/s. Fraser10cold median/worst 1384.35/1393.90ms; cold prefill9 median 3901tok/s, allcached0; minimum CMP free 823MiB. Full selected8/256 references,15 MiaAI signatures,source/artifact closure and observed cap restoration pass. No own C build/test overlap. C2-C8, mixed, pause and full1M work unmeasured by this window. Compared with matched layer0: code +12.15%; prose/structured also increase; Fraser median/worst +3.00/+3.20ms. FAIL strict no-worse TTFT for a balanced-focus choice; selected only for explicit code/single/decode. No1M capacity inference: this arm has2358MiB less free memory at65K. Current HC/forms, no added lossy arithmetic; not official-exact. Current full-vocabulary reference distance, corpusPPL and all-width bit equality unmeasured. Historical S06 eight-position numerics remain in the source registry. Source:evidence/gxf_s10_single_layers1_strict_xf18_v1.json. Fresh raw-main mixed comparison xf19: 39980, explicit65K; scenario order C1/C2burst/C2stagger/C4burst/C4stagger/C8burst/C8stagger. BATCH8 whole-window rates 128.661/145.732/133.334/161.279/159.154/181.848/179.383; trueTHIN1 122.756/122.618/119.106/122.719/122.579/122.622/122.647tok/s. These14.3k/0/690 controls use BATCHcore3 or THINwide1024/pipeline1/layers1, not the S10 axis settings. 112cross-family request/text/reason/native-count/finish signatures and96non-solo comparisons per arm pass; each has selected8/256+35M closure. M warm-short SSE gaps BATCH/THIN 0.473759/0.020419s; native overlap both warm True/False. Minimum CMP free 425/3203MiB. SSE gaps are not native token clocks; one-slot serialization is not pause-free overlap. BATCH90%mixed-floor screen=True; same-recipe SSE repeat delta +4.747ms with different preceding traffic. No latency gate waived or tuple admitted. S10freshmixed17 was not run; other concurrencies/full1M remain unmeasured. Source:evidence/xf19_raw_mixed_comparison_v1.json (both independently pinned strict summaries).

### original_reference_serial_m1

Original-weight official-reference arithmetic on the PP THIN serial M1 schedule with capacity512; default off. Standard batched prompts, physical ring wrap, rollback and TP remain open scope.

GPU split: PP5. Pipeline depth: 1. Serving slots: 1.

Numerical class: `reference_arithmetic`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--official_hc_rows=1
--official_reference=1
--card_order=0,1,3,4,2
--rows=1
--context_tokens=512
--wide_rows=0
--full_steps=0
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--speculative=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--card_memory_kept_free_mib=0
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
--prefix_reuse_exact=0
--session_fork=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--official_hc_rows=1
--official_reference=1
--card_order=0,1,3,4,2
--rows=1
--context_tokens=512
--wide_rows=0
--full_steps=0
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--speculative=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--card_memory_kept_free_mib=0
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
```

The original-weight reference recipe uses PP THIN serial M1, one session, context capacity 512. XR57 qualifies the production prepared-program prelude over 263 positions: all 34,000,640 full-vocabulary F32 logits and the first-eight-position block/carry endpoints across all 40 layers match the pinned original serial source. Two autonomous 256-draw real CLI arms match every source token ID and selected F32 logit bit; exact and control repeats pass. The fixed horizon includes post-EOS draws with --ignore_eos=1; ordinary EOS stopping remains the default. XR59 preserves canonical mc_check2 hashes 41eeb9c16e10/f49e8badff47 at both 2048/1024 widths. XR50b and XR53 provide the stated release linear/core/router and state/site/Engram/projection component proofs, including BF16 carrier and all-visible-index controls. Earlier XR48/XR49 retain their scoped source/state/cache proofs; those do not become a new production general-cache claim. Final-binary CLI/server/default and quiet-cost receipts, including final C1 cost, are maintained externally in COSTS.md and REPORT_v4.md and must pass before shipping. Prefix reuse/forks, speculative decoding, standard batched-prompt prefill, longer contexts, physical ring wrap, rollback, TP and image execution are outside this initial recipe. No balanced/default arithmetic or profile promotion is selected.

### original_pp_banked_single

Retained raw Original PP5 banked head/session6 route; no default tuple selects it after the same-binary decode win of TP4_PRO at pipeline depth 2 with 1 serving slot.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=2
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=2
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Retained raw PP5 banked head/session6. Historical 575 independent full-F32 head vectors and short logical-state scopes match native-PRO balanced, not strict original exactness. Banked+6 paired C1 versus PP5 session0 preserves all outputs and gains0.10/9.65/7.99percent structured/code/prose; five-bank captures78/42/42/42/42 reuse144 graphs, preparation0.380s versus1.554s in separate leases and factory heap5450664 versus6813888bytes by the old same-shape formula. Later same-binary head-to-head preserves all outputs but TP4_PRO at pipeline depth 2 with 1 serving slot (session0) is faster in every decode genre:284.74/203.40/148.02 versus250.51/193.00/131.28tok/s. Banked retains much lower TTFT but no axis now selects it. Raw recipe uses native PRO PP5 layout,8allocated slots/pipeline5 at65536context, DSpark5/COST1 and one active workload. Generate uses1slot/pipeline1 with no speed claim. C2 regresses; prefill, vision, full-context and strict exactness remain unqualified. Rebased integration requires its native merge gate; defaults stay0.

### original_pp_session6

Original PP5 balanced/code/prose balanced/decode plan with session acceptance6; eight allocated serving slots. Measured PP5 component candidate only; no active tuple is added and no TP4_PRO route or PP5 route at pipeline depth 8 is replaced.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=6
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Paired Original PP5 confirmation: six arms off/6/10/10/6/off, C1/C4/C8, identical T0 outputs; seeded cold T1 off/6/6/off also identical. Acceptance6 code gains8.79/13.36/6.88%, prose6.94/7.83/7.73%; structured within spread. Acceptance10 code3.48/6.98/3.55%, prose3.73/4.40/4.93%. CodeC4 TTFTp90 off/6/10=139.8/166.8/143.4ms. Select6 for balanced/decode focus and10 for TTFT; this is a scoped tradeoff, not an absolute latency optimum. Measured at65536 context, eight allocated slots, native PRO, canonical PP5 layout, COST1/12700/2200/2700, DSpark5 and head0. Generate uses one slot/pipeline1 without a generate speed claim. T1 identity covers the observed seeds, not distributional or strict original equivalence. Vision and full-context trajectories remain held; no per-value575 recapture is claimed. Later same-binary resolver confirmation at C1/C4 preserves all outputs but excludes session6 from structured balanced/decode after a0.231 percent C1 loss beyond0.0071 percent repeat spread. Code/prose keep6 for decode gains; the balanced category retains6 by the qualified workload decision. ProseC4 TTFTp90 off/6/10=112.5/138.3/112.6ms: about26ms cost for6, so TTFT focus keeps10. Structured TTFT keeps10; its decode changes are within measured spread. These are per-category decisions, not a no-loss claim for every genre on session6. Session policies are route-local modifiers. These PP5 depth5 observations do not qualify them on TP4_PRO (pipeline depth 2, 1 serving slot) or PP5 (pipeline depth 8, 8 serving slots); the older faster measured routes and all prior holds remain. No Original TTFT tuple was selectable in the pre-modifier registry, so session10 remains candidate metadata until a scoped tuple is jointly admitted.

### original_pp_ttft10

Original PP5 TTFT resolver plan with session acceptance10; eight allocated serving slots, one or multiple active workloads. Measured PP5 component candidate only; no active tuple is added and no TP4_PRO route or PP5 route at pipeline depth 8 is replaced.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=10
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=10
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Paired Original PP5 confirmation: six arms off/6/10/10/6/off, C1/C4/C8, identical T0 outputs; seeded cold T1 off/6/6/off also identical. Acceptance6 code gains8.79/13.36/6.88%, prose6.94/7.83/7.73%; structured within spread. Acceptance10 code3.48/6.98/3.55%, prose3.73/4.40/4.93%. CodeC4 TTFTp90 off/6/10=139.8/166.8/143.4ms. Select6 for balanced/decode focus and10 for TTFT; this is a scoped tradeoff, not an absolute latency optimum. Measured at65536 context, eight allocated slots, native PRO, canonical PP5 layout, COST1/12700/2200/2700, DSpark5 and head0. Generate uses one slot/pipeline1 without a generate speed claim. T1 identity covers the observed seeds, not distributional or strict original equivalence. Vision and full-context trajectories remain held; no per-value575 recapture is claimed. Later same-binary resolver confirmation at C1/C4 preserves all outputs but excludes session6 from structured balanced/decode after a0.231 percent C1 loss beyond0.0071 percent repeat spread. Code/prose keep6 for decode gains; the balanced category retains6 by the qualified workload decision. ProseC4 TTFTp90 off/6/10=112.5/138.3/112.6ms: about26ms cost for6, so TTFT focus keeps10. Structured TTFT keeps10; its decode changes are within measured spread. These are per-category decisions, not a no-loss claim for every genre on session6. Session policies are route-local modifiers. These PP5 depth5 observations do not qualify them on TP4_PRO (pipeline depth 2, 1 serving slot) or PP5 (pipeline depth 8, 8 serving slots); the older faster measured routes and all prior holds remain. No Original TTFT tuple was selectable in the pre-modifier registry, so session10 remains candidate metadata until a scoped tuple is jointly admitted.

### original_pp_structured0

Original PP5 structured balanced/decode plan with session acceptance0, the measured head0 control; eight allocated serving slots. Measured PP5 component candidate only; no active tuple is added and no TP4_PRO route or PP5 route at pipeline depth 8 is replaced.

GPU split: PP5. Pipeline depth: 5 (generate 1). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--pipeline_steps=5
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=1
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5
--numerics=exact
--cmp_order=reference
--linear_order=1
--linear_profile=0
--pro_emulation=0
--card_order=0,1,3,4,2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--wide_rows=1024
--rows=8
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--draft=dspark
--draft_block=5
--draft_positions=5
--card_memory_kept_free_mib=0
--original_head_offload=0
--official_hc_rows=0
--official_reference=0
--context_tokens=65536
--pipeline_steps=1
--draft_policy=1
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
```

Same-binary six-arm session0/6/10 confirmation at C1/C4 preserved complete outputs in all arms. Session6 structured C1 loses0.231 percent beyond0.0071 percent repeat spread; structured balanced/decode therefore selects the measured session0 control. Session10 remains the TTFT plan. All other PP5 COST1/DSpark5 settings are unchanged. Generate retains one slot/pipeline1 without a speed claim. No strict exactness, new575-vector, vision or full-context qualification. Session policies are route-local modifiers. These PP5 depth5 observations do not qualify them on TP4_PRO (pipeline depth 2, 1 serving slot) or PP5 (pipeline depth 8, 8 serving slots); the older faster measured routes and all prior holds remain. No Original TTFT tuple was selectable in the pre-modifier registry, so session10 remains candidate metadata until a scoped tuple is jointly admitted.

### engram_disk_held

Experimental immutable Engram placement with resident prefixes, bounded block cache and serial/direct or prepared io_uring reads. No axis enables it before native qualification.

GPU split: default. Pipeline depth: default. Serving slots: default.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
(none)
```

Serve additions:

```text
(none)
```

Generate base:

```text
(none)
```

CPU byte, corruption, replica-loss and concurrent-reader tests; random I/O microbenchmark only. No native serving gain claimed.

### exl3_exact_shaping

EXL3 exact mode (owner, 6 Nov 2026: "On EXL3, exact takes the same shaping and strictness but is not official-exact"): GPU split TP4_EXL3 on the four CMPs with exact numerics, the reference CMP order and the FP32 wire (fixed rank-order sums, no BF16 ring, no relaxed order), DSpark at eight rows, pipeline depth 1 and one session. The weights are quantized, so it is labelled not official-exact.

GPU split: TP4_EXL3. Pipeline depth: default. Serving slots: 1.

Numerical class: `reference_arithmetic`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_exl3
--numerics=exact
--tp_wire_bf16=0
--speculative=2
--rows=8
```

Serve additions:

```text
--session_slots=1
```

Generate base:

```text
--placement=tp4_exl3
--numerics=exact
--tp_wire_bf16=0
--speculative=2
--rows=8
```

The per-split q4 run of 8 Nov 2026 on arms on_a/on_d: `--placement=tp4_exl3 --speculative=2 --rows=8` at pipeline depth 1 and 1 serving slot, exact numerics and FP32 wire, 158.13/117.18/85.76 tok/s structured/code/prose C1, TTFT p50 26.0/35.9/35.4 ms, the pair self-consistent and outputs recorded. --numerics=exact, --tp_wire_bf16=0 and --session_slots=1 are the split's raw defaults, stated so exact never inherits relaxed arithmetic.

### thin_fixed_a4nx

TP4_A4NX (2 Dec 2026): THIN with fixed full draft depth five, one serving slot and 2048-row prefill. Canonical sharded THIN head and draft-head strategy. On the A4NX map, its own GPU split.

GPU split: TP4_A4NX. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

TP4_EXL3's thin_fixed on the A4NX map with I8X2 (1-2 Dec 2026): startup fit 4 sessions at 1M (the 2.9 bpw map 1); one 1M needle found, 1M prefill 3,881 tok/s, 1M decode 10.0 ms/token; 4x1M (thin) first turns 1,057 s, decode 100.8 tok/s in all, needles 4/4; Fraser C1 241.7, C4 214.0 tok/s at 1M; T=0 C1/C4 texts equal auto-BATCH's and explicit BATCH's 17/17. the A4NX map (codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), lossy against TP4_EXL3's 2.9 bpw map: golden 435 at R=6 on TP4 (1 Dec 2026, full reference): top-1 62,353/66,409 (93.89 %), NLL 0.169101, PPL 1.184240 (1.0996x of exact 1.076975), KL mean 0.09370, RMS logit delta 1.0268; 2.9 bpw: 96.20 %, PPL 1.0446x of exact; I8X2 against FP16 operands on release54 at R=6: NLL 0.159080 against 0.159054, top-1 94.31 % against 94.35 %.

### thin_fixed_fitq

TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's route (THIN with fixed full draft depth five, one serving slot and 2048-row prefill) on a FITQ map, its own GPU split.

GPU split: TP4_FITQ. Pipeline depth: 2. Serving slots: 1.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

Serve additions:

```text
--session_slots=1
--prefix_reuse=0
```

Generate base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8,6
--wide_rows=2048
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=2
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--card_memory_kept_free_mib=0
--draft_policy=0
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
--batch_core_once=2
```

TP4_A4NX's route with --placement=tp4_fitq, measured on the FITQ map (the FITQ codebook's routed experts, weight format 7, from an in-tree FITQ 1.0 encode; its descriptor's quality none) at 5f18e709 (5 Dec 2026): at 65536 x 8 slots on thin steps (10 sessions fit thin; BATCH's set alone holds 7) donor C1 structured/code/prose 333.0/227.4/146.3 tok/s, C8 aggregate 328.8/216.4/147.7; Fraser C1 207.75 tok/s (TTFT 1521 ms), C4/C8 aggregate 180.8/181.2; at 5040026c (FITQ I8X2 decode at two blocks a multiprocessor: one layer's decode call at 8 rows 271/275/256 us at K2/K2.5/K3, was 295/307/282) C1 335.4/231.8/148.8, C8 aggregate 332.0/220.1/150.1, Fraser C1 213.1, C4/C8 aggregate 181.7/183.6; one session at 1M (with --tp_parallel_launch=1: step graphs full on cards 1 3): 1M prefill 3,353 tok/s, decode 10.4 ms/token, needle found, Fraser C1 220.4 tok/s. The same window's TP4_A4NX 2.2 bpw map on the same binary (BATCH 8 at 65536): C1 380.3/259.9/195.8, C8 aggregate 1005.8/679.4/607.5, Fraser C1 275.1 tok/s.

### batch_adaptive_a4nx

TP4_A4NX (2 Dec 2026): BATCH with the measured row/verifier menu and adaptive draft prices. On the A4NX map, its own GPU split.

GPU split: TP4_A4NX. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_a4nx
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

TP4_EXL3's batch_adaptive on the A4NX map with I8X2 (1-2 Dec 2026): at 64K x 8 C1 code/structured/prose 272.6/372.2/196.3 tok/s, C8 aggregate 741.7/990.5/593.2, cold nine 3,401 tok/s; at 4x1M (the concurrency=balanced default reruns with this set) decode 245.6 tok/s in all against thin's 100.8, Fraser C4 354.7 against 214.0, C1 263.0 against 241.7, needles 4/4, step graphs 240 MiB a card; T=0 texts equal thin's 17/17. the A4NX map (codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), lossy against TP4_EXL3's 2.9 bpw map: golden 435 at R=6 on TP4 (1 Dec 2026, full reference): top-1 62,353/66,409 (93.89 %), NLL 0.169101, PPL 1.184240 (1.0996x of exact 1.076975), KL mean 0.09370, RMS logit delta 1.0268; 2.9 bpw: 96.20 %, PPL 1.0446x of exact; I8X2 against FP16 operands on release54 at R=6: NLL 0.159080 against 0.159054, top-1 94.31 % against 94.35 %.

### batch_adaptive_fitq

TP4_FITQ (R&D, 5 Dec 2026): TP4_A4NX's route (BATCH with the measured row/verifier menu and adaptive draft prices) on a FITQ map, its own GPU split.

GPU split: TP4_FITQ. Pipeline depth: 1. Serving slots: 8.

Numerical class: `same_bits`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--exl3_expert_rotation=3
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8,8,12,12,16,24,32,48
--batch_verifiers=1,2,2,4,4,4,8,8
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500,21500,28600,30000,32000,39000,46000,58000
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

Serve additions:

```text
--session_slots=8
--prefill_first=1
--prefix_reuse=0
--prefill_decode_rows=1024
--prefill_decode_rounds=1
--prefill_decode_waiters=0
--prefill_order=3
```

Generate base:

```text
--placement=tp4_fitq
--numerics=relaxed
--cmp_order=reference
--tp_wire_bf16=1
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--pipeline_steps=1
--step_graphs=1
--exl3_tc_moe=1
--tp_head_mma=1
--tp_trunk_mma=1
--tp_ordered_wide=1
--tp_head_shards=1
--tp_head_stream=1
--tp_draft_shards=1
--tp_draft_layers=1
--exl3_expert_rotation=3
--speculative=2
--draft_block=5
--draft_positions=5
--draft_learned_acceptance=1
--draft_base_us=13000
--draft_tail_us=0
--draft_row_us=1200
--tp_split_least_rows=512
--card_memory_kept_free_mib=0
--batch_rows=8
--batch_verifiers=1
--batch_wide_head=1
--batch_draft_rows=1
--batch_step_us=19500
--draft_policy=2
--batch_core_once=2
--draft_session_acceptance=0
--batch_plan_ties=0
--exl3_tc_product_blocks=0
--tp_decode_round_once=0
--official_hc_rows=0
```

TP4_A4NX's route with --placement=tp4_fitq, measured on the FITQ map (the FITQ codebook's routed experts, weight format 7, from an in-tree FITQ 1.0 encode; its descriptor's quality none) at 5f18e709 (5 Dec 2026): at 65536 it holds 7 sessions (at 8 cards 1 3 are 220 MiB short while cards 0 2 keep about 10 GB: the host fit). 7 slots: donor C1 structured/code/prose 335.9/238.9/165.6 tok/s, C8 (8 streams on 7 slots) aggregate 696.5/476.5/400.0; Fraser C1 233.6 tok/s, C4/C8 aggregate 304.1/320.8. With --tp_draft_shards=0 (the draft whole on card 0, no layer drafting) it holds 8, at 2048 wide rows: C1 325.4/232.9/159.2, C8 aggregate 861.6/552.3/428.1; Fraser C1 222.65, C4/C8 aggregate 287.9/344.0. Those two knobs are the set's fallback knobs since 30706a7e: the concurrency=balanced default at 8 explicit sessions reruns with them (oracle: the set 7, 2 at 2048 wide rows; the fallback 8, 8 at 2048) and serves BATCH 8 at 2048 wide rows: C1 327.0/236.0/160.9, C8 aggregate 848.4/546.6/426.7; Fraser C1 216.9, C4/C8 aggregate 286.1/344.0. The same window's TP4_A4NX 2.2 bpw map (8 sessions): C1 380.3/259.9/195.8, C8 aggregate 1005.8/679.4/607.5, Fraser C1 275.1, C4/C8 368.8/444.1. Since 7 Dec 2026 the fallback knob is --tp_draft_layers=0 alone (cli_run.c batch_auto_after_fit): the draft stays sharded, the result card shares the batched draft's final rows and every rank verifies and cuts them itself. LDLQ-encoded FITQ map, 8 sessions at 65536, 1024 wide rows, Fraser T=0 (7 Dec 2026), against the old fallback: C1 271.2 tok/s at 16.53 ms a step (259.8, 17.25), C4 aggregate 457.2 at 38.32 (443.7, 39.21), C8 aggregate 557.1 at 61.12 ms and 4.458 tokens a step (550.0, 61.80, 4.417); every text_sha256 equal (C1, C4, C8 and mixed-length C8), golden 54 at R=6 bit-equal; free MiB of ranks 0-3 2351/415/11289/415 (1399/569/11443/569); neither holds 8 at 2048 wide rows on that map (3).

### original_pp_depth8_a4nx

PP5_A4NX (owner, 2 Dec 2026): PP5's pipeline at measured depth8 over its hybrid map, the CMPs' layers A4NX on the tensor cores at the full intermediate, the PRO's original. Its own GPU split.

GPU split: PP5_A4NX. Pipeline depth: 8 (generate 2). Serving slots: 8.

Numerical class: `draft_only`. Declared lossy knobs: none.

Each line below is one argv token; embedded spaces and semicolons stay in that token.

Serve base:

```text
--placement=pp5_a4nx
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=8
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

Serve additions:

```text
--session_slots=8
--prefix_reuse=0
--prefill_order=0
--original_batch=0
```

Generate base:

```text
--placement=pp5_a4nx
--numerics=exact
--cmp_order=reference
--linear_profile=0
--linear_order=1
--pro_emulation=0
--card_order=0,1,3,4,2
--rows=8
--wide_rows=1024
--full_steps=1
--prefill_cone=1
--chunks_in_flight=1
--step_graphs=1
--speculative=2
--draft_block=5
--draft_positions=5
--draft_policy=0
--card_memory_kept_free_mib=0
--pipeline_steps=2
--layout=vision: card 0; embedding: card 0; layers 0..7: card 0; layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; layers 29..39: card 4; head: card 4; draft head: card 4
--official_hc_rows=0
--tp_pipeline_overlap=0
--original_chunk_core=0
--original_dense_staged=0
--original_wide_experts=0
--draft_learned_acceptance=0
--draft_session_acceptance=0
--batch_plan_ties=0
--draft_base_us=12700
--draft_tail_us=2200
--draft_row_us=2700
```

PP5's original_pp_depth8 route on the PP5_A4NX hybrid map (v010-pp5a4nx, 2 Dec 2026): not yet measured on this split; PP5's evidence holds for its schedule only. the PP5_A4NX hybrid map (the CMPs' layers' routed experts from codebrandes/DeepSeek-V4.1-Flash-1017-A4NX-2.2bpw @ 2aaf191c, the PRO's layers 29..39 in the original format; its descriptor's quality none) with I8X2 decode operands (--exl3_tc_form=1, the split's default), the PRO, attention and shared experts PP5's own arithmetic; lossy against PP5 on A4NX layers: the A4NX map on TP4 (v010-a4nx P4, golden 435 at R=6, full reference): top-1 93.89 %, PPL 1.0996x of exact; PP5_A4NX's own golden capture is pending (v010-pp5a4nx).

## Cross-axis rules

Five kinds of rule join the sets of one row; each is declared in axes.json and applied by the
generator or, for the slot count, by startup. A cap clamps a knob that one source sets above another
source's bound; a floor raises a knob below what another source's setting needs; a set may apply only
with values of another axis, and is left out elsewhere, never refused; a concurrency set may apply on
serve only at one final `--session_slots` count, and elsewhere the row runs its concurrency=balanced row;
a recipe may yield one of its knobs to the axis that owns it, so the recipe's measured value runs
wherever that axis's set of the row gives none. Startup prints each applied cap or floor after its key
on the `axes from` line. A bound reads its bounding knob after that knob's own bounds, one level (the
generator refuses a longer chain), and a knob several bounds name takes the first, in declared order,
that changes it.

Caps and floors:

- cap: `--rows` bounds `--draft_block`, `--draft_positions`: --rows caps the proposals verified per round at rows - 1 (cli_run.c). A draft block or depth that another source of the row sets above that cap is clamped to it: the extra block positions cost time and verify nothing (r5c on TP4_PRO: depth 7 on rows 6 with arm 1 lost 10.2 % to r5s, rows 6 with arm 1 at depth 5, 232.3 -> 208.5 tok/s code C1). Bounds act on the final values, explicit ones included, and change only inserted knobs: an explicit --rows=6 keeps the clamp, --rows=8 lifts it; an explicit bounded knob is never altered and is validated as usual. A cap never lowers a knob below the least its parser takes (--draft_block 5, --draft_positions 1), also where the final speculation is off and the clamped draft knobs are inert, noted inactive (a raw --rows=1 --speculative=0 parses).
- floor: `--tp_draft_shards`=`1` (under `--batch_draft_rows`) raises `--tp_draft_layers`: Sharded BATCH draft rows keep their draft layers where those are inserted (without layers, since 7 Dec 2026, the result card shares the batched draft's final rows and every rank verifies and cuts them itself: TP4_FITQ's fallback knob --tp_draft_layers=0, a given word). Where the final --tp_draft_shards=1 and --batch_draft_rows are composed or given (TP4_EXL3 concurrency=multiple), an inserted --tp_draft_layers is raised to 1, the value every BATCH tuple ran with before the per-split tables. Bounds act on the final values: an explicit --tp_draft_shards=1 keeps the raise, --tp_draft_shards=0 or --batch_draft_rows=0 removes it; an explicit --tp_draft_layers is never altered and is validated as usual.
- cap: `--tp_head_shards` bounds `--tp_draft_shards`: The draft's shards need the target head's (ds41f_options.c: --tp_draft_shards needs --tp_head_shards=1). TP4_EXL3's base inserts --tp_head_shards=1 and --tp_draft_shards=1, and an explicit knob replaces only its own key, so before this cap an explicit --tp_head_shards=0 left the inserted draft shards at 1 and the parser refused the command: where the final --tp_head_shards is 0, an inserted --tp_draft_shards is lowered to 0, and the explicit knob wins alone. An explicit --tp_draft_shards is never altered and is validated as usual.
- cap: `--tp_draft_shards` bounds `--tp_draft_layers`: This cap mirrors the draft-shards part of the parser's layers rule (ds41f_options.c: --tp_draft_layers needs TP4_EXL3 with the BF16 wire and --tp_draft_shards=1, on BATCH also --batch_draft_rows=1 and --batch_wide_head=1): where the final --tp_draft_shards is 0, given or lowered by the head-shards cap, an inserted --tp_draft_layers (focus=decode's, or the BATCH rows' raised one) is lowered to 0. No bound follows the rule's other parts, so an explicit --tp_wire_bf16=0 or, on BATCH, --batch_draft_rows=0 under focus=decode's layers, or --batch_wide_head=0 under any BATCH row's, is still refused. A bound reads its bounding knob after that knob's own bounds, one level (the generator refuses a longer chain), and a knob several bounds name takes the first, in declared order, that changes it, so the floor above no longer raises the layers once the head-shards cap has lowered the draft shards. An explicit --tp_draft_layers is never altered and is validated as usual.
- cap: `--wide_rows` bounds `--prefill_decode_rows`: --wide_rows caps --prefill_decode_rows (cli_options.c: a capped chunk is whole full-cone granules up to the wide rows). A TP4 split's BATCH set inserts --prefill_decode_rows=1024 beside its 1,024 wide rows; where the final --wide_rows is lower (an explicit --wide_rows=512, or a fit ladder's rung, which reruns the command with it) the inserted cap follows it, where the parser would otherwise refuse the command. Bounds act on the final values, explicit ones included, and change only inserted knobs: an explicit --prefill_decode_rows is never altered and is validated as usual. A cap never lowers a knob below the least its parser takes (0: no cap, the old schedule, where --wide_rows is 0).

Sets that apply only with values of another axis:

- TP4_EXL3 category=prose: only with concurrency=multiple
- TP4_EXL3 category=structured: only with concurrency=multiple
- TP4_A4NX category=prose: only with concurrency=multiple
- TP4_A4NX category=structured: only with concurrency=multiple
- TP4_FITQ category=prose: only with concurrency=multiple
- TP4_FITQ category=structured: only with concurrency=multiple
- TP4_FITQ exactness=fast: only with category=code

Sets that apply on serve only up to one serving slot count (`--session_slots=max`, the default, is
the fit's count up to it; above it the row runs its concurrency=balanced row, and startup says how
many sessions fit). A concurrency=balanced serve of that split takes the set where it holds its floor
(cli_fit.c batch_least_over_thin), then serves as many as the set fits (cli_run.c
batch_auto_after_fit):

- TP4_EXL3 concurrency=multiple: up to `--session_slots=32`
- TP4_A4NX concurrency=multiple: up to `--session_slots=8`; where the set holds fewer than its floor, its fit with `--tp_draft_layers=0` (rows where no other value gives those knobs)
- TP4_FITQ concurrency=multiple: up to `--session_slots=32`; where the set holds fewer than its floor, its fit with `--tp_draft_layers=0` (rows where no other value gives those knobs)

Recipe knobs yielded to the axis that owns them:

- PP5 concurrency=multiple (`original_pp_depth8`): `--layout`
- PP5_A4NX concurrency=multiple (`original_pp_depth8_a4nx`): `--draft_block`, `--draft_positions`, `--draft_policy`, `--draft_session_acceptance`, `--layout`

Rows with an applied cap or floor: 84.
- TP4_PRO code/balanced/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_PRO code/balanced/balanced/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_PRO code/fast/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_PRO code/fast/balanced/decode: --draft_block 7 -> 5 (bounded by --rows=6 from focus=decode); --draft_positions 7 -> 5 (bounded by --rows=6 from focus=decode)
- TP4_EXL3 code/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 code/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 prose/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 structured/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_EXL3 balanced/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX code/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX prose/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX structured/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_A4NX balanced/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ code/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ prose/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ structured/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/balanced/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/balanced: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/ttft: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- TP4_FITQ balanced/fast/multiple/prefill: --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from concurrency=multiple)
- PP5_A4NX code/balanced/single/balanced: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/balanced/single/ttft: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/balanced/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/balanced/single/prefill: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/balanced: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/ttft: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/decode: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)
- PP5_A4NX code/fast/single/prefill: --draft_block 7 -> 5 (bounded by --rows=6 from concurrency=single); --draft_positions 7 -> 5 (bounded by --rows=6 from concurrency=single)

## Inactive draft knobs

Each axis value's set is inserted on every row of its split. A set of draft knobs acts only with speculation: its `axes from` line carries
`(inactive: no device draft on this route)`, which startup prints only where the final speculation is off (a route without the device draft, or an explicit `--speculative=0`). Every base runs the device draft, so the rows below are those whose composition has none.

Rows with inactive draft knobs: none.

## Quality budget

Proposed conservative incremental screen, not an established quality guarantee or an owner-selected default. No lossy candidate has passed; additional lossy fast routes remain held.

Budget admitted: `false`.
Required strata: code/short, code/long, prose/short, prose/long, structured/short, structured/long.

A lossy strategy needs a paired, held-out receipt per knob and stratum. Every receipt records
source hashes, metric and agreement denominators, raw and centered errors, uncertainty and
a whole-workload rate gain. Synthetic receipts cannot enter generated runtime data.

- Paired token-weighted KL and worst-row KL against current balanced arithmetic.
- Full-logit deviation with input, call shape and rounding scope recorded.
- Held-out teacher-forced PPL/NLL fixture and its token denominator.
- T=0 selected-token and full-output agreement rate, including native counts and finish.
- Reference-tier comparison where an applicable R target exists.
- Whole-workload speed benefit under the same request/capacity/runtime conditions.
- Apply every limit separately to code/prose/structured and context strata; predeclare held-out inputs and unique-request/token denominators.
- Report raw and row-offset-removed logit errors, tail/worst strata and uncertainty; no corpus-PPL claim from an eight-token smoke probe.
- Reject a candidate exceeding any limit from every axis tuple; raw low-level use remains outside the qualified table.

Proposed limits:

```json
{
  "mean_KL_nats_max": 0.001,
  "p99_KL_nats_max": 0.01,
  "PPL_ratio_vs_balanced_max": 1.01,
  "row_offset_removed_logit_RMS_max": 0.02,
  "row_offset_removed_logit_absolute_max": 0.1,
  "teacher_forced_top1_agreement_min": 0.999,
  "complete_T0_response_agreement_min": 0.99,
  "pinned_reference_tool_schema_cases_agreement_min": 1.0
}
```

## Performance envelope

Proposed 10% performance envelope for paired qualification. The all-balanced2048 EXL3 candidate failed server memory admission and is held. A replacement must pass its own paired gates before becoming a recommendation; no CLI axis default is selected.

```json
{
  "mixed_C1_rate_vs_best_THIN_min": 0.9,
  "mixed_C2_C4_C8_rate_vs_best_BATCH_min": 0.9,
  "code_balanced_non_code_rate_vs_own_best_min": 0.9,
  "Fraser_median_TTFT_delta_vs_default_ms_max": 0,
  "Fraser_worst_TTFT_delta_vs_default_ms_max": 0,
  "long_prefill_decode_pause_delta_vs_default_s_max": 0
}
```

Apply the mixed floor separately at C1/C2/C4/C8 and the non-code floor separately to prose and structured at each code-balanced cell. Use paired default/candidate controls with the same binary, client, prompts and capacity; record cold/warm scope, input identities, repetitions and uncertainty. Fraser median/worst TTFT and the long-prefill decode pause must be no worse than the default. A failed envelope restores a nonempty candidate hold without changing the limits.

S04 gxf11 fixed-depth versus gxf12 session-adaptive measurements give prose C4 290.6 versus 377.5 tok/s (23.0% lower) and C8 381.8 versus 488.8 (21.9% lower), rejecting that fixed-depth multiple-user compromise at 10%. C1 prose 163.6 versus 167.8 is 2.5% lower and fits the proposed margin. Those C1 points are BATCH measurements, not proof against best THIN. The new current-math candidate must prove the actual mixed C1/C2-C8 envelope, memory, identity and latency objectives.

A qualification-candidate rule names every axis value explicitly and can bypass only the
concurrency-compromise hold. It cannot bypass tier, original-weight, vision or numerical
gates. A failed envelope returns the rule to a nonempty hold; the margin is not relaxed.

## Complete tuple map

The map contains 1080 rows: 6 GPU splits by 180 full tuples. Each cell names the axis values whose sets it inserts (raw: none). A held row inserts nothing.

| Category | Exactness | Concurrency | Focus | PP5 | TP4_PRO | TP4_EXL3 | TP4_A4NX | TP4_FITQ | PP5_A4NX | Seven-bucket targets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| code | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| code | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| code | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| code | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| code | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| code | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| code | balanced | single | balanced | category=code+concurrency=single; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+concurrency=single; draft_only | decode_accuracy, decode_fast |
| code | balanced | single | ttft | category=code+concurrency=single+focus=ttft; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| code | balanced | single | decode | category=code+concurrency=single+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| code | balanced | single | prefill | category=code+concurrency=single+focus=prefill; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| code | balanced | multiple | balanced | category=code+concurrency=multiple; draft_only | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | multiple | ttft | category=code+concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | balanced | multiple | decode | category=code+concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | multiple | prefill | category=code+concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | balanced | balanced | balanced | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | balanced | ttft | category=code+focus=ttft; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | balanced | balanced | decode | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| code | balanced | balanced | prefill | category=code+focus=prefill; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| code | fast | single | balanced | category=code+exactness=fast+concurrency=single; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+concurrency=single; draft_only | decode_fast |
| code | fast | single | ttft | category=code+exactness=fast+concurrency=single+focus=ttft; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+concurrency=single; draft_only | prefill_fast |
| code | fast | single | decode | category=code+exactness=fast+concurrency=single+focus=decode; lossy | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+exactness=fast+focus=decode; lossy | category=code+concurrency=single+focus=decode; draft_only | decode_fast |
| code | fast | single | prefill | category=code+exactness=fast+concurrency=single+focus=prefill; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+concurrency=single+focus=prefill; draft_only | prefill_fast |
| code | fast | multiple | balanced | category=code+exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+exactness=fast+concurrency=multiple; lossy | category=code+concurrency=multiple; draft_only | throughput_fast |
| code | fast | multiple | ttft | category=code+exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+exactness=fast+concurrency=multiple; lossy | category=code+concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| code | fast | multiple | decode | category=code+exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | category=code+concurrency=multiple+focus=decode; draft_only | category=code+concurrency=multiple+focus=decode; draft_only | category=code+exactness=fast+concurrency=multiple+focus=decode; lossy | category=code+concurrency=multiple+focus=decode; draft_only | throughput_fast |
| code | fast | multiple | prefill | category=code+exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | category=code+concurrency=multiple; draft_only | category=code+concurrency=multiple; draft_only | category=code+exactness=fast+concurrency=multiple; lossy | category=code+concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| code | fast | balanced | balanced | category=code+exactness=fast; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code; draft_only | throughput_fast |
| code | fast | balanced | ttft | category=code+exactness=fast+focus=ttft; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code; draft_only | throughput_fast, prefill_fast |
| code | fast | balanced | decode | category=code+exactness=fast+focus=decode; lossy | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+focus=decode; draft_only | category=code+exactness=fast+focus=decode; lossy | category=code+focus=decode; draft_only | throughput_fast |
| code | fast | balanced | prefill | category=code+exactness=fast+focus=prefill; lossy | category=code; draft_only | category=code; draft_only | category=code; draft_only | category=code+exactness=fast; lossy | category=code+focus=prefill; draft_only | throughput_fast, prefill_fast |
| prose | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| prose | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| prose | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| prose | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| prose | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| prose | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| prose | balanced | single | balanced | concurrency=single; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_accuracy, decode_fast |
| prose | balanced | single | ttft | concurrency=single+focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| prose | balanced | single | decode | concurrency=single+focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| prose | balanced | single | prefill | concurrency=single+focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| prose | balanced | multiple | balanced | concurrency=multiple; draft_only | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | multiple | ttft | concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | balanced | multiple | decode | concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | multiple | prefill | concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | balanced | balanced | balanced | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | balanced | ttft | focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | balanced | balanced | decode | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_accuracy, throughput_fast |
| prose | balanced | balanced | prefill | focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| prose | fast | single | balanced | exactness=fast+concurrency=single; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_fast |
| prose | fast | single | ttft | exactness=fast+concurrency=single+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_fast |
| prose | fast | single | decode | exactness=fast+concurrency=single+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_fast |
| prose | fast | single | prefill | exactness=fast+concurrency=single+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_fast |
| prose | fast | multiple | balanced | exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast |
| prose | fast | multiple | ttft | exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| prose | fast | multiple | decode | exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | category=prose+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_fast |
| prose | fast | multiple | prefill | exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | category=prose+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| prose | fast | balanced | balanced | exactness=fast; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast |
| prose | fast | balanced | ttft | exactness=fast+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast, prefill_fast |
| prose | fast | balanced | decode | exactness=fast+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_fast |
| prose | fast | balanced | prefill | exactness=fast+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_fast, prefill_fast |
| structured | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| structured | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| structured | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| structured | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| structured | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| structured | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| structured | balanced | single | balanced | concurrency=single; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_accuracy, decode_fast |
| structured | balanced | single | ttft | concurrency=single+focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| structured | balanced | single | decode | concurrency=single+focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| structured | balanced | single | prefill | concurrency=single+focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| structured | balanced | multiple | balanced | concurrency=multiple; draft_only | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | multiple | ttft | concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | balanced | multiple | decode | concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | multiple | prefill | concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | balanced | balanced | balanced | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | balanced | ttft | focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | balanced | balanced | decode | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_accuracy, throughput_fast |
| structured | balanced | balanced | prefill | focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| structured | fast | single | balanced | exactness=fast+concurrency=single; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_fast |
| structured | fast | single | ttft | exactness=fast+concurrency=single+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_fast |
| structured | fast | single | decode | exactness=fast+concurrency=single+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_fast |
| structured | fast | single | prefill | exactness=fast+concurrency=single+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_fast |
| structured | fast | multiple | balanced | exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast |
| structured | fast | multiple | ttft | exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| structured | fast | multiple | decode | exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | category=structured+concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_fast |
| structured | fast | multiple | prefill | exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | category=structured+concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| structured | fast | balanced | balanced | exactness=fast; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast |
| structured | fast | balanced | ttft | exactness=fast+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast, prefill_fast |
| structured | fast | balanced | decode | exactness=fast+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_fast |
| structured | fast | balanced | prefill | exactness=fast+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_fast, prefill_fast |
| vision | exact | single | balanced | held vision | held vision | held vision | held vision | held vision | held vision | exact, decode_accuracy |
| vision | exact | single | ttft | held vision | held vision | held vision | held vision | held vision | held vision | exact, prefill_accuracy |
| vision | exact | single | decode | held vision | held vision | held vision | held vision | held vision | held vision | exact, decode_accuracy |
| vision | exact | single | prefill | held vision | held vision | held vision | held vision | held vision | held vision | exact, prefill_accuracy |
| vision | exact | multiple | balanced | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | multiple | ttft | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | exact | multiple | decode | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | multiple | prefill | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | exact | balanced | balanced | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | balanced | ttft | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | exact | balanced | decode | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy |
| vision | exact | balanced | prefill | held vision | held vision | held vision | held vision | held vision | held vision | exact, throughput_accuracy, prefill_accuracy |
| vision | balanced | single | balanced | held vision | held vision | held vision | held vision | held vision | held vision | decode_accuracy, decode_fast |
| vision | balanced | single | ttft | held vision | held vision | held vision | held vision | held vision | held vision | prefill_accuracy, prefill_fast |
| vision | balanced | single | decode | held vision | held vision | held vision | held vision | held vision | held vision | decode_accuracy, decode_fast |
| vision | balanced | single | prefill | held vision | held vision | held vision | held vision | held vision | held vision | prefill_accuracy, prefill_fast |
| vision | balanced | multiple | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | multiple | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | balanced | multiple | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | multiple | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | balanced | balanced | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | balanced | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | balanced | balanced | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast |
| vision | balanced | balanced | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| vision | fast | single | balanced | held vision | held vision | held vision | held vision | held vision | held vision | decode_fast |
| vision | fast | single | ttft | held vision | held vision | held vision | held vision | held vision | held vision | prefill_fast |
| vision | fast | single | decode | held vision | held vision | held vision | held vision | held vision | held vision | decode_fast |
| vision | fast | single | prefill | held vision | held vision | held vision | held vision | held vision | held vision | prefill_fast |
| vision | fast | multiple | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | multiple | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| vision | fast | multiple | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | multiple | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| vision | fast | balanced | balanced | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | balanced | ttft | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| vision | fast | balanced | decode | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast |
| vision | fast | balanced | prefill | held vision | held vision | held vision | held vision | held vision | held vision | throughput_fast, prefill_fast |
| balanced | exact | single | balanced | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| balanced | exact | single | ttft | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| balanced | exact | single | decode | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, decode_accuracy |
| balanced | exact | single | prefill | original_reference_serial_m1; reference_arithmetic | held exactness=exact | exl3_exact_shaping; reference_arithmetic | held exactness=exact | held exactness=exact | held exactness=exact | exact, prefill_accuracy |
| balanced | exact | multiple | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | multiple | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | exact | multiple | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | multiple | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | exact | balanced | balanced | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | balanced | ttft | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | exact | balanced | decode | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy |
| balanced | exact | balanced | prefill | held exact scope | held exactness=exact | held exact scope | held exactness=exact | held exactness=exact | held exactness=exact | exact, throughput_accuracy, prefill_accuracy |
| balanced | balanced | single | balanced | concurrency=single; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_accuracy, decode_fast |
| balanced | balanced | single | ttft | concurrency=single+focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_accuracy, prefill_fast |
| balanced | balanced | single | decode | concurrency=single+focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_accuracy, decode_fast |
| balanced | balanced | single | prefill | concurrency=single+focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_accuracy, prefill_fast |
| balanced | balanced | multiple | balanced | concurrency=multiple; draft_only | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | multiple | ttft | concurrency=multiple+focus=ttft; draft_only | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | balanced | multiple | decode | concurrency=multiple+focus=decode; draft_only | held concurrency=multiple | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | multiple | prefill | concurrency=multiple+focus=prefill; draft_only | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | balanced | balanced | balanced | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | balanced | ttft | focus=ttft; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | balanced | balanced | decode | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_accuracy, throughput_fast |
| balanced | balanced | balanced | prefill | focus=prefill; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_accuracy, throughput_fast, prefill_accuracy, prefill_fast |
| balanced | fast | single | balanced | exactness=fast+concurrency=single; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | decode_fast |
| balanced | fast | single | ttft | exactness=fast+concurrency=single+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single; draft_only | prefill_fast |
| balanced | fast | single | decode | exactness=fast+concurrency=single+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | concurrency=single+focus=decode; draft_only | decode_fast |
| balanced | fast | single | prefill | exactness=fast+concurrency=single+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | concurrency=single+focus=prefill; draft_only | prefill_fast |
| balanced | fast | multiple | balanced | exactness=fast+concurrency=multiple; lossy | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast |
| balanced | fast | multiple | ttft | exactness=fast+concurrency=multiple+focus=ttft; lossy | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple; draft_only | throughput_fast, prefill_fast |
| balanced | fast | multiple | decode | exactness=fast+concurrency=multiple+focus=decode; lossy | held concurrency=multiple | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | concurrency=multiple+focus=decode; draft_only | throughput_fast |
| balanced | fast | multiple | prefill | exactness=fast+concurrency=multiple+focus=prefill; lossy | held concurrency=multiple | concurrency=multiple; same_bits | concurrency=multiple; same_bits | concurrency=multiple; draft_only | concurrency=multiple+focus=prefill; draft_only | throughput_fast, prefill_fast |
| balanced | fast | balanced | balanced | exactness=fast; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast |
| balanced | fast | balanced | ttft | exactness=fast+focus=ttft; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | base; draft_only | throughput_fast, prefill_fast |
| balanced | fast | balanced | decode | exactness=fast+focus=decode; lossy | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | focus=decode; draft_only | throughput_fast |
| balanced | fast | balanced | prefill | exactness=fast+focus=prefill; lossy | base; draft_only | base; draft_only | base; draft_only | base; draft_only | focus=prefill; draft_only | throughput_fast, prefill_fast |

Hold conditions:

- fast: Additional lossy routes are held: no admitted empirical error budget or complete paired numerical/whole-workload receipts. This hold does not prohibit identical non-lossy balanced plans.
- vision: Vision-axis selection awaits a vision benchmark and applicable runtime/identity evidence.
