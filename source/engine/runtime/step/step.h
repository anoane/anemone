/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step.h: the step driver, which runs a model's programs (model_program.h) one step at a time and knows no model.
 *
 * Contract:
 *   - create takes thin programs that program_prepare made from one plan, for distinct row counts (a step runs the
 *     one of the fewest rows that holds it), each with the first's segments (but for their launches) and hand-offs;
 *     wide ones (model_program.h): each the front of the first program, a thin one, in segments and hand-offs, run by a
 *     front step of exactly its rows; and full ones: all of it but its head, less the hand-offs of no entry ratio
 *     behind their last segment, which only the head reads (cone programs are STATUS_UNSUPPORTED until the
 *     device-driven driver of wide_prefill.md). It checks them against one
 *     another and the cards: one plan's cards, limits and offsets; every card, launch range, segment, hand-off and
 *     area names something that exists (a thin program has no views; each card that runs a wide program's launches
 *     has the same views, slabs of its rows one behind the other in the arena, which a step writes and uploads);
 *     every area and every copy at its largest (row_count rows, or every session's entries to the context limit)
 *     lies inside its arenas. It obtains everything a step uses: page-locked staging for the
 *     step area, the n-gram rows, the largest set of hand-offs and the result, and each session's token history
 *     (the context limit of every slot). Nothing is allocated per step, and nothing runs on a card before the first
 *     step. Explicit graph preparation may upload executable graphs before it without running model kernels.
 *   - An explicit BATCH cohort replaces THIN decode programs: up to64 rows/eight sessions, one unchanged88B
 *     round per session slot and <=8-row views above eight rows. A private cold token/EOS domain is required
 *     before work (engine_create attaches it). Every active owner validates before any result/round publication.
 *     Ordinary THIN metadata, its single round and its legacy token-domain contract remain unchanged.
 *   - A step: prepare n-gram rows from committed history plus the step's proposed inputs without changing
 *     committed tokens/counts. The step area and n-gram rows go up; the segments run in order,
 *     the hand-offs after each through staging (a download behind the source card's launches, its wait, an upload
 *     before the destination's next launches); then the result card's result area comes back, and is taken only if
 *     it answers this step. Once all copies and launches complete successfully, the input tokens join
 *     committed host history/counts, including PROPOSED tokens until the caller truncates the rejected suffix.
 *     On any failure those remain unchanged; device state is not rolled back.
 *     The row_count results are valid only on success and must not be used on failure.
 *   - step_run_entry refuses (STATUS_INVALID_ARGUMENT, nothing queued, no history changed) a NULL
 *     argument, a row count of 0 or above the largest program's, a step no program runs (a wide program runs front
 *     steps of exactly its rows, the thin ones up to theirs) and a row that breaks step_records.h or this rule:
 *     a row continues its session (its position is the count of tokens the session holds, with the rows before it
 *     in the step) or, as the session's first row of the step, goes back to a position at or below that count: the
 *     tokens before it stay (0 begins the session again). The caller keeps only what the model's state still holds
 *     behind such a position (the engine: serving_cursor.h's kept granule and lag).
 *   - Every slot starts at seed 0, temperature 0 and top_p 1; these, and settings set later, reach the card that
 *     samples with the next step (with a pipeline: the next step that samples).
 *   - Deferred mirrors. A front step leaves to a mirror sync each hand-off of an entry ratio behind a segment of its
 *     front that goes to a card running a segment of the front before it and none behind it there (for
 *     example: layer 20's pool entries and keys going back to the cards of earlier front layers in an interleaved
 *     layout), where all of them leave one card behind one segment; state flows forward (model_program.h), so nothing a
 *     front step runs reads them. Each session keeps the range of positions its front steps wrote since its last
 *     sync. A step of other rows first syncs the range of each of its sessions behind which its own rows lie (once:
 *     the range is then empty), from the card they leave to each card they go to, in pieces through the session block
 *     (step_sessions.c), before any segment reads them: without a pipeline at the step's start; with one, before the
 *     leaving card's visit that those hand-offs follow, the cards they go to standing still. A snapshot's save syncs
 *     its session first; a load leaves its session synced. A layout whose hand-offs back go to no such card defers
 *     nothing.
 *   - Expert pauses (model_program.h): create holds each to its segment, card and arena, a card's slots to be the same
 *     in all its pauses, at least jobs_per_row times the program's rows and apart from every area and copy above on
 *     that card, the pauses to name the host experts in order, each once, and every program's pauses and host
 *     experts to be the first's. step_host_experts_attach copies every host expert they name out of the host
 *     arena into page-locked staging memory, once: a step of programs with host experts is refused before it. At a
 *     pause the job table of the step's rows comes back; each job that names a host expert by its tag gets the slot
 *     that holds that expert, else the next of the card's in turn that no job of the pause took, and that expert goes
 *     up into it; the job then points there (the same bytes for the same kernels), and the table goes up again
 *     before the next segment. A job whose offsets are neither all below slots_offset nor one tag three times fails
 *     the step with STATUS_DEVICE_ERROR.
 *   - Every wait is bounded by the driver's limit. Failure permanently fails this driver.
 *     Destroy waits for pending work. If staging_retire is supported, pending blocks transfer to backend
 *     ownership until every possible reader retires by successful completion or actual successful drain/close.
 *     Otherwise the legacy quarantine remains allocated. A failed close/drain is not retirement; no device
 *     recovery or rollback is promised. Driver metadata and callbacks are never retained by the backend.
 *   - One thread uses a driver (a pipeline's workers are its own). The cards and the programs are the driver's until
 *     it is destroyed.
 */
#ifndef STEP_H
#define STEP_H

#include <stdbool.h>
#include <stdint.h>

#include "engine/backend/backend_seam.h"
#include "engine/engram/engram.h"
#include "engine/program/program_records.h"
#include "common/status.h"
#include "engine/program/step_records.h"
#include "engine/program/program_attach.h"

#define STEP_MOST_PINNED_EXPERT_BYTES \
	(64ull << 30u) /* page-locked host experts: a 64 GiB card's worth */
#define STEP_PIPELINE_MOST 8u /* steps in flight at once */
/* The Engram step records (engram_step_create) of one driver at most: its own, for steps without a pipeline, and one a
 * slot of its pipeline. A serve's driver and its decode lane's take them from one flight, and the prompt fronts of four
 * cards one a card and table. */
#define STEP_DRIVER_ENGRAM_RECORDS (1u + STEP_PIPELINE_MOST)
#define STEP_FRONT_ENGRAM_RECORDS 8u
#define STEP_BOTH_DRIVERS_ENGRAM_RECORDS (2u * STEP_DRIVER_ENGRAM_RECORDS)
#define STEP_SERVE_ENGRAM_RECORDS \
	(STEP_BOTH_DRIVERS_ENGRAM_RECORDS + STEP_FRONT_ENGRAM_RECORDS)

struct step_driver;

/* programs: program_count of 1 or more; cards: their card_count entries, numbered as theirs. engram: NULL for
 * programs that read no n-gram rows. model: the model's numbers, copied (a kept granule that is no power of two is
 * STATUS_INVALID_ARGUMENT). On failure driver_out is untouched and nothing is left allocated. */
MUST_CHECK result_status step_driver_create(
	const struct backend_operations *backend,
	struct device_card *const *cards,
	const struct execution_program *const *programs, uint32_t program_count,
	const struct engram_record *engram,
	const struct step_model_numbers *model, uint64_t wait_limit_nanoseconds,
	struct step_driver **driver_out);
void step_driver_destroy(struct step_driver *driver); /* accepts NULL */

/* Optional synchronous BATCH prefill. The scheduler fills count consecutive original front
 * rows once. Each call consumes one turn. Stage zero on return means the whole front landed.
 * Until then the scheduler keeps this slot out of every other step. On cancellation it must
 * invalidate the slot, since device windows can already have wrapped. */
struct step_front {
	struct step_front_program program;
	uint32_t capacity, count, stage;
	uint64_t admission;
	uint32_t lookahead; /* consecutive rows forecast after count */
	struct step_front_transfers *transfers;
	struct step_row_record
		rows[]; /* chronological rows, lookahead and interleaved packing */
};
MUST_CHECK result_status step_front_attach(
	struct step_driver *driver, const struct step_front_program *program);
struct step_front *step_front_of(struct step_driver *driver);
MUST_CHECK result_status step_front_run(struct step_driver *driver,
					bool refresh);

/* Startup-only immutable alternatives, indexed by the actual pipeline ring slot. Bank0 names exactly the
 * driver's current ordinary/image tables. Every bank preserves their areas, topology, state, views and leases;
 * launch records may name separately owned transient planes. Programs outlive the driver; caller tables do not.
 * Attach after image alternatives and before graphs, history or steps. Ordinary PP only; no host expert pauses.
 * The pipeline depth must not exceed bank_count (1..STEP_PIPELINE_MOST). Eager execution uses bank0.
 * owner_guard keeps an older flight's last visit ahead of a younger first visit on that card if their rows share
 * any session, including headless prompt rows. Distinct owners retain ordinary readiness. This supplements all
 * original visit leases; it does not permit a bank's slot to be reused until every card and finish retire it.
 * Refusal publishes nothing, queues no work, and leaves the driver unchanged. */
MUST_CHECK result_status step_flight_programs_attach(
	struct step_driver *driver, const struct step_flight_programs *banks,
	uint32_t bank_count, uint32_t program_count,
	const struct visit_lease *owner_guard);

/* Optional TP startup schedule; ordinary programs/segment records and their printed bytes are unchanged.
 * Each pair is two adjacent segments of one layer/stage on distinct cards, enqueued before either's outgoing waits.
 * No pair overlaps another, crosses a front/draft boundary, pauses for experts or hands data to its own peer.
 * The descriptors name exactly the driver's programs in their existing order; each is the first's pair prefix.
 * arithmetic_identity is the same nonzero TP rounding/shard recipe stamp for every program. The attachment copies
 * an immutable map at load and changes snapshot identity only for this driver. No caller table is retained.
 * It must precede steps, graphs, pipeline, image alternatives and loaded session history; host experts are refused.
 * TP pipeline_start retains the queue/finish API through one coordinator: complete flights execute serially,
 * every group member queues before peer waits, and all cards retire before the next flight uses shared state.
 * Queue depth is host admission capacity; this mode promises no GPU overlap.
 * Missing/malformed/late attachment is INVALID_ARGUMENT. A failed driver answers its failure. No work is queued.
 */
MUST_CHECK result_status step_companions_attach(
	struct step_driver *driver,
	const struct step_companion_program *programs, uint32_t program_count);

/* Wider optional groups, with the same immutable range table: first_segment and second_segment are the first
 * and last members. members is exactly2 or4, every range has that many consecutive distinct-card segments,
 * and no front/draft boundary or intra-group handoff cuts it. As with pairs, all members enqueue before any
 * wait; failure attempts the remaining members before group drain. Ordinary pair attachment still requires2.
 * This is startup-only and inherits companion attachment's lifetime, refusal and output contracts. */
MUST_CHECK result_status
step_groups_attach(struct step_driver *driver,
		   const struct step_companion_program *programs,
		   uint32_t program_count, uint32_t members);

/* An independent graph on another card for this program's four-member
 * front. Attach after graph preparation, before any steps. The caller
 * keeps the card and graph open until the driver ends. */
MUST_CHECK result_status step_auxiliary_attach(
	struct step_driver *driver, const struct execution_program *program,
	struct device_card *card, uint32_t graph);

/* After a groups attach: each card's submissions of a group from a thread of its own (a launcher a card), the step's
 * thread waiting for all of them before the group's hand-offs and waits; the same launches on each card in the same
 * order (only the host's order across cards changes: a graph's launch costs the host hundreds of microseconds). A
 * driver without groups, a second call or a thread that does not start is STATUS_INVALID_ARGUMENT (nothing
 * started). The launchers stop with the driver. front_steps_only: they take a front step's groups and any group with
 * a member eager; a graph step of no front row launches in turn on the step's thread (decode's graph launches contend
 * from several threads). */
MUST_CHECK result_status step_launchers_start(struct step_driver *driver,
					      bool front_steps_only);

/* After TP groups attach, before graphs, a pipeline or any step: cards with identical n-gram table masks
 * upload from the first such card's gathered staging bytes. Eager and queued TP flights gather cards in ascending
 * order; every flight still owns its immutable block until it retires. No arena, arithmetic or snapshot identity
 * changes. The ordinary path retains separate gathers. NULL, no groups/tables, a repeat or late call is
 * INVALID_ARGUMENT; a failed driver returns its failure. No work or allocation occurs. */
MUST_CHECK result_status step_engram_share(struct step_driver *driver);

/* After TP groups attach, before graphs, a pipeline or any step: while a step of step_run_entry runs, the n-gram rows
 * of the chunk its caller expects next (step_chunk_expected) are gathered into the same staging, once the step's own
 * rows are on every card. The step that comes then gathers only the rows that differ, so its bytes are those it would
 * have gathered itself, whatever was expected. The memory: a row's ids once more and two row records, for the largest
 * program. A driver whose tables are read by step I/O answers OK and expects nothing; one with a pipeline gathers at
 * the submit, behind the step in flight. NULL, no groups/tables, a repeat or late call is INVALID_ARGUMENT; no memory
 * OUT_OF_MEMORY, the driver as it was; a failed driver returns its failure. */
MUST_CHECK result_status step_engram_ahead(struct step_driver *driver);

/* Before the first step, a BATCH driver: verifiers[program] (program_count, the driver's) the drafting sessions a step
 * of that BATCH program may hold, as its draft walks were prepared (the model's batch_verifiers); a step
 * that draws then takes the fewest-row BATCH program holding its rows and its drafting sessions. 0 for a program not
 * BATCH. A second attach, a driver not BATCH or a count above the sessions is STATUS_INVALID_ARGUMENT. */
MUST_CHECK result_status step_batch_verifiers_attach(struct step_driver *driver,
						     const uint32_t *verifiers,
						     uint32_t program_count);
/* The drafting sessions a step of the driver's BATCH program of rows rows may hold (of several such programs, the
 * fewest); 0: no such program. Several BATCH programs may share a row count once their verifiers are attached
 * (distinct counts): a step takes the one of fewest verifiers that holds its drafting sessions. */
uint32_t step_batch_verifiers(const struct step_driver *driver, uint32_t rows);
/* The driver's BATCH programs as rows_out[i] / verifiers_out[i], fewest rows first and of equal rows fewest
 * verifiers first (the order in which a drawing step looks for the first that holds it); their count, 0 when there
 * are more than most (or none). */
uint32_t step_batch_layout(const struct step_driver *driver, uint32_t *rows_out,
			   uint32_t *verifiers_out, uint32_t most);
/* The most sessions that may draft in one step, whatever rows they bring up to the largest BATCH program's: the
 * drafting sessions of the last program in that order. More of them find no program once their rows need the largest
 * one, so more sessions than these take turns. 0: no BATCH program, or a largest one without a whole draft walk. */
uint32_t step_batch_sessions(const struct step_driver *driver);

/* host_arena: host_byte_count bytes (loader.h); NULL when the programs keep no expert in host memory. A failed driver
 * answers its failure. A NULL driver, a second attach, no arena for host experts and an expert outside it are
 * STATUS_INVALID_ARGUMENT, more than STEP_MOST_PINNED_EXPERT_BYTES of them
 * STATUS_OUT_OF_MEMORY, and staging memory refused its status; then nothing stays allocated. */
MUST_CHECK result_status step_host_experts_attach(struct step_driver *driver,
						  const void *host_arena,
						  uint64_t host_byte_count);

/* A NULL argument, a slot at or above the session capacity, a temperature that is negative or not finite and a
 * top_p outside (0, 1] are STATUS_INVALID_ARGUMENT. */
MUST_CHECK result_status step_session_set(struct step_driver *driver,
					  uint32_t session_slot,
					  const struct step_session *settings);

/* Optional, once before any step: capture coalesced runs in program/create order, then wait for their uploads.
 * A driver never prepared stays eager. BUSY (the card's graph table, or its memory, is full) stops captures
 * only on that card: prepared runs use graphs, the remaining runs stay eager. Success can therefore mean zero
 * graphs. No capture executes model kernels.
 * Missing graph operations return UNSUPPORTED. NULL, late and repeated calls return INVALID_ARGUMENT.
 * Every accepted attempt consumes the one startup opportunity, including UNSUPPORTED and allocation failure.
 * Other capture refusals discard the unpublished table; successful completion proof leaves an eager driver.
 * DEVICE_ERROR or a failed bounded completion wait permanently fails it. Every graph, even one abandoned after
 * a failed preparation or driver destruction, stays the card's until card close; repeated drivers share that
 * fixed capacity. Programs remain immutable through driver destruction. Backend graph nodes copy their launch
 * arguments, and graph replay reads changing step data only through stable arena offsets. This API proves no
 * agreement with the original model and selects no serving preset. */
MUST_CHECK result_status step_graphs_prepare(struct step_driver *driver);
/* Before step_graphs_prepare: the driver's THIN program of rows rows is a spare one, below another whose steps give its
 * rows the same bits. Its graphs are captured behind every other program's, and where a card is full before them or by
 * them the driver leaves it out: its rows go in the next THIN program's steps. No such program, or a driver with flight
 * banks: nothing changes. */
void step_spare_rows(struct step_driver *driver, uint32_t rows);
bool step_spare_left_out(const struct step_driver *driver);
/* The cards whose graphs filled (BUSY: the card's graph table or its memory) at a successful step_graphs_prepare,
 * one bit a card, whose later segments run eager (a spare program's own apart: no step takes it then); 0 before it,
 * after a refusal and for NULL. */
uint32_t step_graph_full_cards(const struct step_driver *driver);

/* BATCH is initially eager only: an initial depth1 declaration succeeds without queued workers; other
 * depths, repeated and late declarations refuse. Submit/finish remain unavailable; run validates all owners
 * before committing host history. The engine uses one multi-owner flight, including for one session.
 * Optional, once before any step and after graphs. Companion groups use one coordinator and serial whole flights
 * (above); ordinary programs use the per-card workers described here. Up to depth
 * (2 to STEP_PIPELINE_MOST) of them at once: each takes its card's next ready task, a step's visit of the card
 * (model_program.h), of the oldest step, so a card visited twice a step runs a later step's first visit while an
 * earlier step's second waits for its inputs, or as the driver's schedule says (step_pipeline_schedule_choose;
 * step_pipeline.c: the orders, the leases and why it cannot deadlock). A hand-off
 * goes down by its source's worker behind the run that writes it and up by its destination's before the visit that
 * reads it, behind the source's mark, through the staging of the step's slot. Steps may end out of order; a finish
 * takes them in order. Programs with expert pauses are STATUS_UNSUPPORTED; NULL, late and repeated starts
 * and a depth outside the range INVALID_ARGUMENT; then the driver stays as it was. step_run_entry is then a submit
 * and its finish. Every wait of the pipeline is timed: nothing moving for the driver's limit fails it. */
MUST_CHECK result_status step_pipeline_start(struct step_driver *driver,
					     uint32_t depth);
/* The per-card workers' schedule (step_pipeline.c's top), chosen before the pipeline starts; the zero record is the
 * driver's own: the oldest step's ready task, a hand-off sent once its copies are queued, a step retired on a card by
 * a wait for the card.
 *   - order DIAGONAL: the ready task of the least diagonal, a step's sequence plus its visit's index, the later step
 *     on a tie: a card visited twice a step queues a later step's first visit ahead of an earlier step's second.
 *   - arrival FRONT: a front step's hand-off counts as sent once its copies arrived (the sender's mark passed);
 *     RETURNS: and a thin step's to a card it visited before, from a submit beside a step in flight on, until one into
 *     an empty pipeline: a step alone keeps its queued hand-offs; ALL: every step's.
 *   - retire MARK: a card's last task of a step records the slot's retire mark, and the step is done on the card once
 *     it passed, instead of a wait for the card at the task's end.
 *   - side copies LARGE: a row hand-off's copies of a MiB or more (a prefill step's) leave the cards' streams for a
 *     download and an upload stream a card, through a device mailbox region each (backend_seam.h's side copies),
 *     opened when the pipeline starts; ALL: every copy of such a hand-off. A card that refuses its mailbox keeps its
 *     copies on its stream (step_side_copy_cards).
 *   - group slack FINE (the zero record's): the TP group coordinator and the overlap's workers sleep with the card
 *     workers' 1 us timer slack, so their polls of a card's wait see a step's end on time; PROCESS keeps the
 *     process's (50 us unless set). Only those workers read it.
 * The gate, the retire mark and the side copies need an ordinary pipeline and the backend's mark_passed (side copies:
 * its side_* calls): without them (TP groups, the overlap's workers, BATCH, no pipeline) they do nothing. The outputs
 * are the same bits under every schedule. Refused, the driver unchanged: NULL, a value out of its range and a started
 * pipeline (INVALID_ARGUMENT). */
enum step_pipeline_order {
	STEP_PIPELINE_ORDER_OLDEST,
	STEP_PIPELINE_ORDER_DIAGONAL
};
enum step_pipeline_arrival {
	STEP_PIPELINE_ARRIVAL_QUEUED,
	STEP_PIPELINE_ARRIVAL_FRONT,
	STEP_PIPELINE_ARRIVAL_RETURNS,
	STEP_PIPELINE_ARRIVAL_ALL
};
enum step_pipeline_retire {
	STEP_PIPELINE_RETIRE_DRAIN,
	STEP_PIPELINE_RETIRE_MARK
};
enum step_side_copies {
	STEP_SIDE_COPIES_OFF,
	STEP_SIDE_COPIES_LARGE,
	STEP_SIDE_COPIES_ALL
};
enum step_group_slack { STEP_GROUP_SLACK_FINE, STEP_GROUP_SLACK_PROCESS };
struct step_pipeline_schedule {
	enum step_pipeline_order order;
	enum step_pipeline_arrival arrival;
	enum step_pipeline_retire retire;
	enum step_side_copies side_copies;
	enum step_group_slack group_slack;
};
MUST_CHECK result_status
step_pipeline_schedule_choose(struct step_driver *driver,
			      const struct step_pipeline_schedule *schedule);
uint32_t
step_side_copy_cards(const struct step_driver
			     *driver); /* a bit a side-open card; 0 for NULL */
/* Experimental five-card companion-prefix/native-tail pipeline, result card 4. Segments before the tail run
 * on cards 0..3; later segments run on card 4. Internal prefix hand-offs keep their ordered copies; tail hand-offs
 * use each flight's staging. Two workers own disjoint cards: every prefix retires its four cards and downloads
 * before reusing CMP scratch; every tail retires its uploads, kernels and results before the next tail.
 * Front steps retire uploads too.
 * Other topologies, mirrors, BATCH and expert pauses refuse. Same cold/depth contract as pipeline_start; that
 * existing entry keeps serial companion flights. No numerical or performance qualification is implied. */
MUST_CHECK result_status step_pipeline_overlap_start(struct step_driver *driver,
						     uint32_t depth);
uint32_t step_pipeline_depth(
	const struct step_driver *driver); /* 1 without a pipeline */
/* A step queued behind those in flight: step_run_entry's refusals, and BUSY with depth steps in flight. Its
 * tokens join the committed history when it is queued, including PROPOSED tokens until the caller truncates the
 * rejected suffix before its session's next submit: a failed step fails the driver. */
MUST_CHECK result_status step_submit(struct step_driver *driver,
				     const struct step_row_record *rows,
				     uint32_t row_count);
/* A forecast, behind a step with prompt rows: the rows its caller now sees the next chunk with. An arrival, a
 * cancellation or a decode round may make that step another, so what is read ahead for these rows is compared with the
 * step's own before use. The last forecast before a step_run_entry counts (step_engram_ahead; a driver without it, or
 * one with a pipeline, takes none). No refusal: rows outside the sessions or the context, or more than a step holds,
 * are no forecast; no step, committed token or result changes; rows is the caller's again when the call returns. */
void step_chunk_expected(struct step_driver *driver,
			 const struct step_row_record *rows,
			 uint32_t row_count);
#if CHECKING_HOOKS_ENABLED
/* A test's: every forecast, on the caller's thread; NULL: nobody's */
extern void (*step_expected_seam)(const struct step_row_record *rows,
				  uint32_t row_count);
#endif
/* Waits for the oldest step in flight and takes its results as step_run_entry does; none in flight, no results
 * or no pipeline: INVALID_ARGUMENT. */
MUST_CHECK result_status step_finish(struct step_driver *driver,
				     struct step_row_result *results_out);

/* The decode lane: lane, a pipelined driver of thin programs over the cards' second queues (backend_seam.h's
 * queue_open), whose areas of a step lie apart from driver's, joins driver, which then owns it: the sessions' committed
 * tokens are one, step_session_set sets both and the lane ends first. From then on either takes steps of any session no
 * row of which is in flight on the other, so a thin step runs while a chunk of other sessions is on the cards; whatever
 * asks for no step in flight asks it of its own driver, and of the session on both. most_beside (1 or more): the lane's
 * steps the scheduler keeps in flight at most while driver has one, so that a chunk is not starved. The hand-offs
 * front steps put off (a session's mirrors) are one account too: the first step of other rows on either brings them
 * up, over its own queue and from its own block. The other queue may run steps on those cards meanwhile: none holds a
 * row of that session, and a sync touches that session's entries alone. Both cold and idle, one session capacity,
 * context and model, the same hand-offs put off and no elastic pool yet (step_pool_attach on driver serves both), else
 * INVALID_ARGUMENT and the lane stays the caller's. */
MUST_CHECK result_status step_lane_attach(struct step_driver *driver,
					  struct step_driver *lane,
					  uint32_t most_beside);
struct step_driver *
step_lane_of(const struct step_driver *driver); /* NULL: none */
uint32_t step_lane_beside(
	const struct step_driver *driver); /* its most_beside; 0: no lane */
/* Of a driver and its lane, each with a step in flight: waits until the oldest step of one has ended or failed and
 * returns that one; its step_finish then takes the results without a wait. Of two that ended the lane's lands first
 * and the driver's next, whatever of the lane ends meanwhile. */
struct step_driver *step_landing_wait(struct step_driver *driver);

/* The last successfully finished step's round. Without DRAFTS it is zeroed with session_slot NO_SESSION.
 * A NULL argument or no finished step is INVALID_ARGUMENT; a failed driver answers its failure. The submitter's
 * thread calls this after run or finish, before finishing another step. Output is untouched on failure. */
MUST_CHECK result_status step_round_take(const struct step_driver *driver,
					 struct step_round *round_out);

/* Last successful round of this active session, unchanged on refusal. BATCH uses a session-indexed
 * table of unchanged88-byte records; legacy THIN returns its one matching owner. The legacy take
 * above refuses a BATCH result with multiple active owners rather than choosing one implicitly. */
MUST_CHECK result_status step_round_take_for_session(
	const struct step_driver *driver, uint32_t session_slot,
	struct step_round *round_out);
/* The most sessions that may draw in one step of so many rows: the driver has a thin program for that number
 * (execution_program's draft_sessions) and for every one from two on; 1: none, or a NULL driver. */
uint32_t step_drafting_users(const struct step_driver *driver, uint32_t rows);
/* Whether so many sessions may draw in one step of two slabs (SHARED_SLABS_ROWS); false for a NULL driver */
bool step_takes_slabs(const struct step_driver *driver, uint32_t users);
/* The admitted device draft block's positions; 0 without a device drafter or with a NULL driver. */
uint32_t step_draft_positions(const struct step_driver *driver);

/* Snapshots of a session (model_program.h's session ranges), for the front end to keep and give back: the bytes of
 * the first token_count tokens, each identity once in identity order. A save writes them through move in pieces, a
 * load reads them through it into every range of each identity; the slot then holds token_ids as its committed
 * tokens (a load that did not end well: none). The function gets each piece once, with its place among the bytes, in
 * any order and from several threads at once, a load's in calls of at most a MiB; then, once all of them are through,
 * one call of no bytes at the end. One that answers false fails the move with STATUS_INPUT_OUTPUT_ERROR.
 *   - begin takes the slot, which no step may touch until the end, and starts the move's threads: they alone call the
 *     function (with no thread to be had, the advance does). Then advance waits at most stay_ns for the next pieces,
 *     a part of the move's block, and copies them between the threads and the cards: STATUS_BUSY_VALUE when more
 *     are to come, and steps of other sessions may go meanwhile; is_ready says whether the next advance has something
 *     to do.
 *     STATUS_OK: every byte is through. end gives the move back, whatever became of it, and waits for no thread.
 *   - A move without a byte moved in limit_ns fails as one whose function answered false. The function may then still
 *     be in a call that does not return: the move keeps its threads, its block and the context until they are back.
 *     The last of them calls context_free with the context after the end, so that may wait for a disk too, which
 *     counts as a call that does not return (without a thread the end calls it). At most STEP_MOVES_HUNG_MOST moves
 *     are kept so: a begin beyond that is STATUS_BUSY_VALUE at once, and the context the caller's still, as at every
 *     begin that fails. The driver's end waits for them a fraction of a second, then leaves them their memory.
 * A NULL argument, a slot beyond the capacity, a count beyond the context or above what a saved slot holds, and a
 * step in flight at a begin or an advance are STATUS_INVALID_ARGUMENT; a card's error fails the driver as a step's
 * does. All for the submitter's thread. */
typedef bool (*step_bytes_function)(void *context, uint64_t byte_offset,
				    unsigned char *bytes, uint64_t byte_count);
#define STEP_MOVES_HUNG_MOST 2u
struct step_move;
struct step_move_request {
	step_bytes_function move;
	void *context;
	void (*context_free)(void *context); /* NULL: the caller's */
	const uint32_t *token_ids; /* a load's, until its end */
	uint64_t limit_ns;
	uint32_t session_slot, token_count;
	bool is_load;
};
uint64_t step_session_bytes(const struct step_driver *driver,
			    uint32_t token_count);
/* The block of the next move page-locked now, tens of milliseconds, and not at its begin: before the driver's first
 * step, for a front end that will move sessions. */
MUST_CHECK result_status step_session_moves_ready(struct step_driver *driver);
MUST_CHECK result_status step_session_move_begin(
	struct step_driver *driver, const struct step_move_request *request,
	struct step_move **move_out);
bool step_session_move_is_ready(struct step_move *move);
MUST_CHECK result_status step_session_move_advance(struct step_driver *driver,
						   struct step_move *move,
						   uint64_t stay_ns);
void step_session_move_end(struct step_driver *driver, struct step_move *move);
/* Reads byte_count bytes of a card's arena from offset into bytes_out (host memory), in pieces through the session
 * block, for the submitter's thread with no step in flight (a pipeline's: every submitted step finished): what a
 * landed step left there, such as the head's logits (anemone capture). A NULL argument, a card the programs do not
 * have or open, a range beyond its arena (the first program's arena_byte_count) and a step in flight are
 * STATUS_INVALID_ARGUMENT, logged, nothing read; a failed driver answers its failure; a card's error fails the driver
 * as a step's does. */
MUST_CHECK result_status step_arena_read(struct step_driver *driver,
					 uint32_t card, uint64_t offset,
					 uint64_t byte_count, void *bytes_out);
/* Front-end work on a card's arena (anemone capture's scorer), for the submitter's thread with no step in flight (as
 * step_arena_read): upload_count bytes of upload go up to the arena at upload_offset, the launches run (their kernels
 * step_kernel_prepare's on this card), then download_pieces pieces of download_count bytes come down into
 * download_out one after the other, the first from download_offset and each download_stride bytes after the one
 * before; queued on the card in that order, through the session block, then waited for. A count of 0 moves or runs
 * nothing that way. Refused (STATUS_INVALID_ARGUMENT, logged, nothing queued) as step_arena_read refuses, and a NULL
 * table or buffer under a count, a piece beyond the arena, a stride below the count with more than one piece, and the
 * bytes moved (the upload's rounded up to the staging alignment) above STEP_SESSION_STAGING_BYTES; a launch the
 * backend refuses is its status, after what was queued is waited for; a card's error fails the driver as a step's
 * does. The step's arrays stay as the work leaves them: the caller writes only bytes the next step writes before it
 * reads them. */
struct step_arena_work {
	uint64_t upload_offset;
	const void *upload;
	uint64_t upload_count;
	const struct kernel_launch *launches;
	uint32_t launch_count;
	uint32_t download_pieces;
	uint64_t download_offset;
	uint64_t download_count; /* of each piece */
	uint64_t download_stride;
	void *download_out;
};
MUST_CHECK result_status step_arena_run(struct step_driver *driver,
					uint32_t card,
					const struct step_arena_work *work);
/* A kernel for step_arena_run, prepared on the driver's card (backend_seam.h's kernel_prepare and its refusals); a
 * NULL argument or no such card is STATUS_INVALID_ARGUMENT, logged; a failed driver answers its failure. */
MUST_CHECK result_status step_kernel_prepare(struct step_driver *driver,
					     uint32_t card,
					     const char *kernel_file_name,
					     const char *function_name,
					     uint32_t argument_byte_count,
					     uint32_t *kernel_out);
/* Quiescent same-card copies into independent destination ranges on every holding card. The caller owns the
 * source read lease and canonical-prefix proof. A checkpoint source additionally requires an actually captured
 * checkpoint at token_count; its window is copied separately, never manufactured from ordinary state.
 * Pending source mirrors return BUSY without changing either slot. All queued copies are drained on failure.
 * Success publishes destination committed history only after every card completes; no sampler/draft state is copied.
 * byte_count_out counts physical range copies, including mirrors and an optional checkpoint, only on success. */
MUST_CHECK result_status step_session_clone(struct step_driver *driver,
					    uint32_t source_slot,
					    uint32_t destination_slot,
					    uint32_t token_count,
					    bool checkpoint,
					    uint64_t *byte_count_out);
/* Discard a quiescent destination's committed/transient history. Its physical bytes are inaccessible to prefix
 * reuse; its next command must begin cold at position zero, whose existing write-before-read contract replaces
 * them. This is not rollback to an earlier prefix. Device failures remain poisoned and cannot cold-fallback. */
MUST_CHECK result_status step_session_discard(struct step_driver *driver,
					      uint32_t session_slot);
/* What a snapshot fits: the arithmetic of the limits and every identity's units, not the cards they lie on. */
uint64_t step_session_identity(const struct step_driver *driver);
/* The elastic session pool (--session_pool=elastic; step_pool.c). A card's arena is a reserved range of addresses
 * (backend_seam.h's card_open_elastic, given the extents of every growing range: program_records.h's
 * session_range_grows) backed granule by granule: what belongs to no session's growth is held at open, and a
 * session's growing ranges for its live tokens as its steps reach them, so offsets, strides, programs and graphs stay
 * the static arena's and a step's bits with them. */
#define STEP_POOL_AHEAD_TOKENS \
	8192u /* a session's holds reach this many tokens past its furthest step, at least */
/* a reach's blocks of ahead_tokens: the one its tokens end in and the one after it */
#define STEP_POOL_REACH_BLOCKS 2u
/* what a card's pool budget leaves free below --card_memory_kept_free_mib: what the driver and the first steps may
 * still take (the elastic fit keeps it too). Measured: at most 8 MiB a card beside the pool's own pages after the step
 * graphs, on TP4_FITQ over one prompt of 957,307 tokens. */
#define STEP_POOL_SAFETY_MIB 256u
/* The tokens a session's first step holds (its reach of one token) within context_tokens: the elastic fit's floor is
 * one session's whole context and every other slot's first step at once, so each served slot can start and one
 * session can always fill its context. */
static inline uint32_t step_pool_first_reach(uint32_t ahead_tokens,
					     uint32_t context_tokens)
{
	const uint64_t reach =
		ahead_tokens == 0 ?
			1u :
			(uint64_t)ahead_tokens * STEP_POOL_REACH_BLOCKS;
	return reach < context_tokens ? (uint32_t)reach : context_tokens;
}
/* The pool of a driver whose cards were opened elastic: each card's granule and the bytes it can still back,
 * ahead_tokens the reach past a session's furthest step (0: none, the over-read audit). Before the first step. */
MUST_CHECK result_status step_pool_attach(struct step_driver *driver,
					  const uint64_t *granule_bytes_of_card,
					  const uint64_t *budget_bytes_of_card,
					  uint32_t ahead_tokens);
/* The pool's host copy (H1, the live host-RAM pool, step 1): every slot's growing ranges whole, each identity once, in
 * one page-locked block of session_capacity slots, downloaded behind the steps from one card an identity every
 * flush_tokens tokens of a slot, the tail left to its page-out. After the attach, before the first step.
 * INVALID_ARGUMENT without a pool or with 0. */
MUST_CHECK result_status step_pool_host_attach(struct step_driver *driver,
					       uint32_t flush_tokens);
#define STEP_POOL_HOST_FLUSH_TOKENS \
	1024u /* --session_host_copy's tokens a download: about 3 MiB in all, once in some 170 decode rounds */
/* A slot whose ranges were written by other than its steps (a load, a clone, a page-in): the copy holds none of it. */
void step_pool_host_reset(struct step_driver *driver, uint32_t session_slot);
/* The pool has a host copy reserved at startup. A pause and resume need no file in that case. */
bool step_pool_host_holds(const struct step_driver *driver);
/* The bytes the host copy transferred so far (0 without one). Any thread. */
uint64_t step_pool_host_bytes(const struct step_driver *driver);
/* Lowers each card's budget to the granules one session of token_count tokens holds there (--session_pool_tokens:
 * the pool backs at most that many tokens of sessions a card, as a block-count override bounds a paged cache);
 * after the attach, before the first step. INVALID_ARGUMENT without a pool or with 0 tokens. */
MUST_CHECK result_status step_pool_cap(struct step_driver *driver,
				       uint32_t token_count);
/* Back the fit's first reach for each served slot before the first step. A failure ends the open. */
MUST_CHECK result_status step_pool_prime(struct step_driver *driver,
					 uint32_t slots);
/* Whether the driver has a pool; then granules_out[card] (card_count entries) the most granules one session of
 * token_count tokens holds on each card, and budgets_out[card] the granules each can back. Both exclude the
 * first reaches already paid for by step_pool_prime. Immutable while serving. */
bool step_pool_need(const struct step_driver *driver, uint32_t token_count,
		    uint64_t *granules_out, uint64_t *budgets_out);
/* How many sessions every card's budget backs at once, the least over the cards, when one holds whole_tokens and every
 * other its first step (step_pool_need of one token: its reach, step_pool_first_reach); 0 without a pool, or where
 * the one does not fit. */
uint32_t step_pool_sessions_backed(const struct step_driver *driver,
				   uint32_t whole_tokens);
/* Holds what session_slot's growing ranges need for token_count tokens (and the reach ahead); OK without a pool; a
 * failed driver's failure, its cards left alone. Each call's granules are runs of their own, and so is the last block
 * of the reach: a trim to an earlier call's tokens, or by less than a block of this one's, gives back all it lets go (a
 * run goes back only whole). */
MUST_CHECK result_status step_pool_grow(struct step_driver *driver,
					uint32_t session_slot,
					uint32_t token_count);
/* Likewise for a reach itself, nothing ahead of it: what a slot held before (step_pool_held), held again, also where an
 * earlier call's tokens lie below it. INVALID_ARGUMENT past the context. */
MUST_CHECK result_status step_pool_hold(struct step_driver *driver,
					uint32_t session_slot, uint32_t reach);
/* Drop past token_count and the reach ahead. At zero keep only a primed reach. No step of the slot may be
 * in flight. The cards finish their queued work before memory goes back. OK without a pool. A failed driver
 * returns its failure and leaves the cards alone. */
MUST_CHECK result_status step_pool_trim(struct step_driver *driver,
					uint32_t session_slot,
					uint32_t token_count);
/* A running session out of the elastic pool and back into its slot (the request's is_load), the whole move in this
 * call, with no step in flight. Out: what the slot holds for its token_count tokens in the ranges that grow (each
 * identity once) goes through move, *held_tokens says how far that reached, and the holds go back to the pool. In: the
 * slot, whatever it holds by then, holds for token_count tokens again and as far as *held_tokens, which the way out
 * left: how much comes back, the same bytes in every range of each identity; what the slot holds past that no step had
 * written. (A step grows its slot for its own rows, so the last token may not be held yet.) Everything else of the
 * session stays in its slot on the cards and in the driver, so its next step is the one it would have taken: the same
 * bits. A failed move is STATUS_INPUT_OUTPUT_ERROR; a slot it was to take out keeps its tokens and their holds. With
 * the pool's host copy (step_pool_host_attach) the growing ranges go to the copy and come back from it instead, move
 * unused.
 * *moved_bytes_out: what went through move, 0 of a move that failed. The context is context_free's from this call on,
 * whatever it answers. */
MUST_CHECK result_status step_session_page(
	struct step_driver *driver, const struct step_move_request *request,
	uint32_t *held_tokens, uint64_t *moved_bytes_out);
/* The tokens session_slot's growing ranges hold now, the reach ahead included; 0 without a pool. */
uint32_t step_pool_held(const struct step_driver *driver,
			uint32_t session_slot);
/* The bytes of card's granules that slots hold now, one that two slots share counted for each, and the card's budget
 * (NULL: not asked); both 0 without a pool. Any thread. */
uint64_t step_pool_card_bytes(const struct step_driver *driver, uint32_t card,
			      uint64_t *budget_out);
/* Transient prompt-end windows (model_program.h). No allocation, only same-card copies, with no step in flight.
 * Every submitted step, including other slots' visits, must be finished. Copies and their waits complete before
 * returning, while no worker owns a card; a later submit may then visit any card again.
 * Save copies the min(boundary, window_rows) rows before boundary; restore copies them back into their ring slots.
 * The caller owns the saved boundary and prefix identity, and guarantees each saved row was computed exactly.
 * A NULL driver, absent ranges, invalid slot, boundary beyond committed history/context or off the pooled granule,
 * and steps in flight are INVALID_ARGUMENT. Card failures poison the driver. Snapshots do not carry checkpoints. */
bool step_checkpoint_supported(const struct step_driver *driver);
MUST_CHECK result_status step_checkpoint_save(struct step_driver *driver,
					      uint32_t session_slot,
					      uint32_t boundary);
MUST_CHECK result_status step_checkpoint_restore(struct step_driver *driver,
						 uint32_t session_slot,
						 uint32_t boundary);
/* A pipeline with a worker a card saves a checkpoint without running empty: step_checkpoint_ride names a session and a
 * boundary for the next step submitted, which holds the session's row at boundary or a later one. Each card copies its
 * windows behind its last task of that step: every older step has run its part there, and the caller submits no row of
 * the session behind it until it has finished; step_finish then finds the copies done. At most STEP_CHECKPOINTS_RIDING
 * a step; the submit takes them, refused or not. _rides: whether this driver can (else step_checkpoint_save, with no
 * step in flight). A driver that cannot, an invalid slot, a boundary off the pooled granule or one too many is
 * INVALID_ARGUMENT, as is the submit of a step that holds no such row of the session or front rows alone. */
#define STEP_CHECKPOINTS_RIDING 8u
bool step_checkpoint_rides(const struct step_driver *driver);
MUST_CHECK result_status step_checkpoint_ride(struct step_driver *driver,
					      uint32_t session_slot,
					      uint32_t boundary);
/* The rows at a prompt's end its programs run whole while front steps carry the others (model_program.h); 0: none. */
uint32_t step_cone_rows(const struct step_driver *driver);
/* The order its programs' CMP sums take: CMP_ORDER_REFERENCE gives a row the same bits at any row count. */
enum cmp_order_code step_cmp_order(const struct step_driver *driver);
/* The rows of its largest wide program (model_program.h): a front step of exactly that many runs it; 0: none. */
uint32_t step_wide_rows(const struct step_driver *driver);
/* A dedicated padded FULL program within its own padding bound. */
bool step_padded_full_fits(const struct step_driver *driver, uint32_t rows);
/* A dedicated padded FULL program at every granule up through capacity. */
bool step_padded_full_ready(const struct step_driver *driver,
			    uint32_t capacity);
/* The rows of its largest program of kind (wide, full or explicit batch) of at most most_rows; 0: none. A front step of
 * exactly a wide program's rows runs it; a step of exactly a full program's rows, none a front row and none with
 * logits, runs that and answers no token (a full program has no head, the model's builder). */
uint32_t step_chunk_rows(const struct step_driver *driver,
			 enum program_kind kind, uint32_t most_rows);
/* The scheduler may submit two consecutive FULL cuts together only when
 * the driver has their exact pair. Clear the selection after submission. */
bool step_full_pair_ready(const struct step_driver *driver, uint32_t first,
			  uint32_t second);
void step_full_pair_take(struct step_driver *driver, uint32_t first);
/* The committed token at position of a session, for its submitter's thread (a cone run again, front_end_seam.h);
 * position below the session's committed count. */
uint32_t step_history_token(const struct step_driver *driver,
			    uint32_t session_slot, uint32_t position);
/* A speculative round's end (front_end_seam.h): the session's committed tokens cut back to its first token_count, for
 * its submitter's thread, so that the n-gram rows of its next step read none of the tokens its rejected rows carried
 * and a row that continues past the cut is refused. A failed driver answers its failure. A NULL driver, a slot beyond
 * the capacity, a count above the tokens the session holds and, unless voids_steps, a session with a step in flight (a
 * pipeline's) are STATUS_INVALID_ARGUMENT, and nothing changes. voids_steps: the session's steps in flight hold only
 * rows past the cut; the submitter finishes them and takes none of their results. The cards keep what the cut rows
 * wrote: a row at a position writes its state before any row reads it (step_records.h), so the next rows write over
 * it. */
MUST_CHECK result_status step_history_truncate(struct step_driver *driver,
					       uint32_t session_slot,
					       uint32_t token_count,
					       bool voids_steps);

MUST_CHECK result_status step_run_entry(struct step_driver *driver,
					const struct step_row_record *rows,
					uint32_t row_count,
					struct step_row_result *results_out);

#if CHECKING_HOOKS_ENABLED
/* Checking-only observation for a quiescent driver, including a failed one. Outputs remain untouched on refusal. */
MUST_CHECK result_status step_committed_history_read(
	const struct step_driver *driver, uint32_t session_slot,
	uint32_t *history_out, uint64_t history_capacity,
	uint32_t *token_count_out);
#endif

#endif
