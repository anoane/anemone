/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Private driver ownership/completion state shared by eager and graph startup. */
#ifndef STEP_DRIVER_H
#define STEP_DRIVER_H
#include <stddef.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <time.h>
#include "step.h"
#include "step_stats.h"
#include "step_rounds.h"

struct engram_step;
MUST_CHECK result_status step_front_transfers_open(struct step_driver *driver,
						   struct step_front *front);
void step_front_transfers_close(struct step_driver *driver,
				struct step_front *front, bool drained);
void step_front_transfers_reset(struct step_front *front);

#define STEP_PAUSE_REGIONS \
	2u /* per expert pause: its jobs in the block, its experts' copies */
#define STEP_SLOT_FIELDS \
	2u /* per slot: the expert it holds plus 1 (0: none), its pause */
#define STEP_SYNC_FIELDS \
	3u /* per mirror sync: its session slot, its first position, the position behind its last */
/* the session block: a mirror sync's pieces and an arena read's */
#define STEP_SESSION_PIECE_BYTES (4ull << 20u)
#define STEP_SESSION_PIECES 16u
#define STEP_SESSION_STAGING_BYTES \
	(STEP_SESSION_PIECES * STEP_SESSION_PIECE_BYTES)
/* a move's block (step_snapshot.c), 256 MiB: more than its disk moves (at 7 GB/s) while a step beside it runs */
#define STEP_MOVE_PIECES 64u
#define STEP_MOVE_BLOCK_BYTES (STEP_MOVE_PIECES * STEP_SESSION_PIECE_BYTES)
#define STEP_NANOSECONDS_PER_SECOND 1000000000ull
#define STEP_WAIT_SEQUENCE_STRIDE 2u
#define STEP_BUSY_SNAPSHOT_ATTEMPTS 8u
#define STEP_ATOMIC_ALWAYS_LOCK_FREE 2u

_Static_assert(ATOMIC_LLONG_LOCK_FREE == STEP_ATOMIC_ALWAYS_LOCK_FREE,
	       "live card counters require always lock-free 64-bit atomics");

struct step_pipeline; /* step_pipeline.c */
struct step_launchers; /* step_companions.c */
struct step_images;
struct step_pool; /* step_pool.c */

/* a prompt-end window to save: step.h's checkpoints */
struct step_checkpoint {
	uint32_t session_slot, boundary;
};

struct step_auxiliary {
	const struct execution_program *program;
	struct device_card *card;
	uint32_t graph;
};

struct step_driver {
	struct step_auxiliary
		*auxiliary; /* by program, outside the arithmetic groups */
	struct device_card *auxiliary_running;
	const struct backend_operations *backend;
	struct step_pipeline
		*pipeline; /* NULL: a step at a time on the caller's thread */
	struct step_pipeline_schedule
		schedule; /* the pipeline's, once it starts (step_pipeline_schedule_choose) */

	const struct execution_program **
		programs; /* the first's card areas and hand-offs are every one's */
	const struct execution_program **
		image_programs; /* parallel table; only steps with IMAGE rows select it */
	const struct execution_program **
		beside_programs; /* [form][program], form 1 the image programs': a step's while takes_beside; a NULL
				    entry: none, the step's own; the table NULL: none at all */
	const struct execution_program **flight_programs,
		**flight_image_programs; /* [bank][program], copied startup pointer tables */
	uint32_t flight_bank_count;
	uint32_t lane_beside; /* step_lane_attach's most_beside */
	size_t flight_graph_stride; /* segments in one bank's ordinary program table */
	struct visit_lease flight_owner_guard;
	const struct engram_record *engram;
	struct engram_step *
		engram_step; /* step I/O without a pipeline (a pipeline slot holds its own); NULL: gathers */
	struct step_images *images;
	unsigned char *staging;
	uint32_t *run_graphs; /* [program][segment]: graph handle + 1, or eager */
	uint32_t *beside_graphs; /* the same of beside_programs' text forms, a NULL one without segments; NULL: eager */
	uint32_t graph_full_cards; /* step_graphs_prepare's cards whose graphs filled (BUSY): later segments eager */
	bool fit_padded_full; /* padded full steps use the smallest whole-granule program that fits */
	uint32_t spare_program; /* step_spare_rows' program + 1; 0: none */
	uint32_t left_out_program; /* that one where a card did not hold its graphs: no step takes it; 0: none */
	uint32_t *companion_segments; /* NULL: ordinary PP; first program's immutable segment-to-peer map */
	uint64_t companion_identity; /* TP arithmetic recipe; absent from ordinary PP snapshot identity */
	struct step_launchers *
		launchers; /* NULL: a group's members submitted in turn on the step's thread */
	uint32_t *histories; /* [session][context limit]; then the per-session counters and sync triples below */
	uint32_t *token_counts; /* [session] */
	uint32_t *next_positions; /* [session]: what a step's check expects */
	/* [session]: the positions front steps wrote that the mirrors lack (step.h), from .. to - 1 */
	uint32_t *mirror_from, *mirror_to;
	uint32_t *mirror_syncs; /* [session][STEP_SYNC_FIELDS]: a step's mirror syncs, without a pipeline */
	uint8_t *deferred; /* [hand-off of programs[0]]: 1 where front steps leave it to the mirror sync */
	uint64_t *hand_off_staging; /* [hand-off] where its bytes lie in the block; then the two */
	/* side copies (backend_seam.h; step_side_copies_open): [hand-off][2] the mailbox region of its download on its
	 * from_card and of its upload on its to_card (BACKEND_SIDE_REGIONS: none, the card's own stream), then their
	 * mailbox offsets; NULL without side copies; and the fewest bytes of a step's copy that goes to the copy
	 * streams */
	uint32_t *side_regions;
	uint64_t *side_offsets;
	uint64_t side_least_bytes;
	uint32_t side_cards; /* a bit a side-open card */
	uint64_t *pause_staging; /* [pause]: its jobs in the block; then where its experts' */
	uint64_t *pause_copies; /* copies begin in expert_copies; then row_ids */
	uint64_t *row_ids; /* [row][table][row of a token] */
	/* step_ahead.c: the ids of the n-gram rows the staging holds now, as row_ids; the rows of a step and those
	 * expected behind it (expected_count); NULL: every step gathers all of its own */
	uint64_t *staged_ids;
	struct step_row_record *ahead_rows;
	uint64_t engram_ticket
		[BACKEND_MAXIMUM_CARDS]; /* the last upload of a card's n-gram rows */
	uint64_t *session_sequences; /* [session]: the last step that carried a row of it */
	unsigned char *expert_copies; /* page-locked; NULL until attached */
	unsigned char *
		session_block; /* page-locked: mirror syncs' pieces; NULL until the first */
	unsigned char *
		move_block; /* page-locked: the next move's; NULL: a move has it, or none was yet */
	struct step_move *
		ended_moves; /* those whose threads are not joined yet (step_snapshot.c) */
	uint64_t *slots; /* [slot of a card][STEP_SLOT_FIELDS] */
	uint64_t pause_mark; /* the pauses so far: the mark of the one that runs */
	uint32_t first_slot[BACKEND_MAXIMUM_CARDS],
		next_slot[BACKEND_MAXIMUM_CARDS];
	struct device_card *cards[BACKEND_MAXIMUM_CARDS];
	uint64_t last_ticket[BACKEND_MAXIMUM_CARDS];
	uint64_t engram_staging[BACKEND_MAXIMUM_CARDS];
	bool uncovered_work
		[BACKEND_MAXIMUM_CARDS]; /* no later copy ticket proves it complete */
	uint32_t unconfirmed
		[BACKEND_MAXIMUM_CARDS]; /* copies no wait has seen finish */
	uint64_t session_staging, result_staging, view_staging, staging_bytes,
		sequence, wait_limit_nanoseconds;
	uint32_t program_count, largest_row_count, table_count, rows_per_token,
		engram_row_bytes, vocabulary_size; /* 0: no n-grams */
	uint32_t *batch_verifiers; /* [program] a BATCH program's drafting sessions a step (step_batch_verifiers_
				      attach); NULL: its rows / (draft positions + 1) */
	/* the card the deferred hand-offs leave (BACKEND_MAXIMUM_CARDS: none), a bit each card they go to, the
	 * first segment they follow */
	uint32_t mirror_source, mirror_cards, mirror_segment;
	result_status failure;
	struct step_round
		last_round; /* last successfully finished step; NO_SESSION without DRAFTS */
	struct step_round_table
		last_rounds; /* BATCH by slot, shared thin by drafting turn */
	uint32_t round_end_token_id;
	bool round_domain_attached;
	bool batch_eager_started; /* cold depth-one declaration; never starts queued workers */
	bool sessions_changed, graphs_attempted, has_finished;
	bool has_guarded_full; /* a FULL alternative checks the actual cone */
	bool takes_cold_full; /* scheduler has a lone cold text owner on this submission */
	bool has_pairs;
	uint32_t pair_first; /* first FULL cut for this submission, or zero */
	bool takes_beside; /* step_beside_programs_take: the next steps take beside_programs' entries */
	/* those that ride on the next step submitted (step_checkpoint_ride) */
	struct step_checkpoint riding[STEP_CHECKPOINTS_RIDING];
	uint32_t expected_count; /* step_ahead.c: the rows expected behind the next step; 0: none */
	uint32_t riding_count;
	bool engram_shared; /* TP only: identical table masks upload the first card's gathered bytes */
	bool borrows_sessions; /* a lane's: its histories are its driver's */
	/* A card's worker alone writes these; pipeline publication happens under its existing lock. */
	uint64_t live_busy_ns[BACKEND_MAXIMUM_CARDS];
	uint64_t live_steps[BACKEND_MAXIMUM_CARDS],
		live_visits[BACKEND_MAXIMUM_CARDS];
	/* Even sequence publishes a coherent (completed time, active wait start) pair to refresh readers.
	 * A card has one writer under the existing worker/borrow ownership; no lock is added to its wait. */
	atomic_ullong live_wait_sequence[BACKEND_MAXIMUM_CARDS];
	atomic_ullong live_wait_completed_ns[BACKEND_MAXIMUM_CARDS];
	atomic_ullong live_wait_started_ns[BACKEND_MAXIMUM_CARDS];
	/* the model's numbers (program_records.h), copied at create; appended, it moves no member */
	struct step_model_numbers model;
	struct step_pool *
		pool; /* the elastic session pool (step_pool.c); NULL: static arenas */
	struct step_driver *
		lane; /* step_lane_attach's, whose histories and counts are this driver's; NULL: none */
	struct step_driver *
		lane_of; /* a lane's: the driver that owns it, whose elastic pool holds its sessions' growth */
	struct step_front
		*front; /* a private continuation. NULL for ordinary steps */
};

/* step_pool.c: what a step's rows reach held before it is queued (OK without a pool), and the pool's end. */
MUST_CHECK result_status step_pool_rows(struct step_driver *driver,
					const struct step_row_record *rows,
					uint32_t row_count);
void step_pool_destroy(struct step_driver *driver);
/* The host copy (step_pool_host_attach): behind a step's queued work on the cards of card_mask, downloads of each of
 * its slots' units wholly below the slot's first row in the growing ranges of those cards, once that is flush_tokens
 * past what the copy holds of the range (a first row below it: a rewind, the copy holds less); OK at once without a
 * host copy. Each range's holding is its card's owner's alone: an overlapped pipeline's sides each queue their own
 * cards. The block goes with the driver's staging (is_read: work may still read it, so it is retired). */
#define STEP_POOL_EVERY_CARD \
	UINT32_MAX /* step_pool_host_queue's card_mask: every card's ranges */
MUST_CHECK result_status step_pool_host_queue(
	struct step_driver *driver, const struct step_row_record *rows,
	uint32_t row_count, uint32_t card_mask);
void step_pool_host_free(struct step_driver *driver, bool is_read);
/* Page out the missing units of the host copy or upload every unit on return. Wait for all transfers. */
MUST_CHECK result_status step_pool_host_page(struct step_driver *driver,
					     uint32_t session_slot,
					     uint32_t token_count, bool is_out);

/* The units of a range for token_count tokens (program_records.h's struct session_range). */
static inline uint64_t step_range_units(const struct session_range *range,
					uint32_t token_count)
{
	const uint64_t wanted =
		range->unit_tokens == 0 ?
			range->unit_count :
			((uint64_t)token_count + range->unit_tokens - 1u) /
				range->unit_tokens;
	return wanted < range->unit_count ? wanted : range->unit_count;
}

/* step_launchers_start's threads stopped and joined (step_companions.c); nothing without them. */
void step_launchers_stop(struct step_driver *driver);

static inline uint64_t step_clock_ns(void)
{
	struct timespec now;
	return clock_gettime(CLOCK_MONOTONIC, &now) == 0 && now.tv_sec >= 0 ?
		       (uint64_t)now.tv_sec * STEP_NANOSECONDS_PER_SECOND +
			       (uint64_t)now.tv_nsec :
		       0;
}

/* What a card is given next, for the last words of the watch on driver calls (backend_seam.h's calls_watch). */
static inline void step_work_note(const struct step_driver *driver,
				  uint32_t card, const char *work,
				  uint32_t rows)
{
	if (driver->backend->work_note != NULL)
		driver->backend->work_note(driver->cards[card], work, rows);
}

/* Waits for copies and work not proven complete by a later copy ticket. */
MUST_CHECK static inline result_status card_wait(struct step_driver *driver,
						 uint32_t card)
{
	const bool has_work = driver->unconfirmed[card] != 0 ||
			      driver->uncovered_work[card];
	if (has_work) {
		(void)atomic_fetch_add_explicit(
			&driver->live_wait_sequence[card], 1,
			memory_order_seq_cst);
	}
	const uint64_t began = has_work ? step_clock_ns() : 0;
	if (has_work) {
		atomic_store_explicit(&driver->live_wait_started_ns[card],
				      began, memory_order_seq_cst);
		(void)atomic_fetch_add_explicit(
			&driver->live_wait_sequence[card], 1,
			memory_order_seq_cst);
	}
	result_status status = driver->unconfirmed[card] == 0 ?
				       STATUS_OK :
				       driver->backend->upload_wait(
					       driver->cards[card],
					       driver->last_ticket[card],
					       driver->wait_limit_nanoseconds);
	driver->unconfirmed[card] =
		status == STATUS_OK ? 0 : driver->unconfirmed[card];
	status = status != STATUS_OK || !driver->uncovered_work[card] ?
			 status :
			 driver->backend->launch_wait(
				 driver->cards[card],
				 driver->wait_limit_nanoseconds);
	driver->uncovered_work[card] =
		status == STATUS_OK ? false : driver->uncovered_work[card];
	if (has_work) {
		(void)atomic_fetch_add_explicit(
			&driver->live_wait_sequence[card], 1,
			memory_order_seq_cst);
		const uint64_t ended = step_clock_ns();
		driver->live_busy_ns[card] +=
			began != 0 && ended >= began ? ended - began : 0;
		atomic_store_explicit(&driver->live_wait_completed_ns[card],
				      driver->live_busy_ns[card],
				      memory_order_seq_cst);
		atomic_store_explicit(&driver->live_wait_started_ns[card], 0,
				      memory_order_seq_cst);
		(void)atomic_fetch_add_explicit(
			&driver->live_wait_sequence[card], 1,
			memory_order_seq_cst);
	}
	return status;
}

/* Refresh only: copies steps/visits under the existing pipeline lock, then samples cumulative busy time including
 * an active wait. Eight nonblocking sequence attempts bound a refresh; contention clears busy_available and leaves
 * its known completed lower bound intact. busy_observed_ns belongs to this sample, separately from engine time. */
void step_live_cards(struct step_driver *driver,
		     struct engine_card_stats *cards, uint32_t card_count);

/* step_snapshot.c, under step.h's session moves, whose arguments the caller has checked: of the ranges the elastic pool
 * grows alone when is_growing_only. No step is in flight at a begin, nor at an advance; stop is the driver's end. */
MUST_CHECK result_status step_snapshot_begin(
	struct step_driver *driver, const struct step_move_request *request,
	bool is_growing_only, struct step_move **move_out);
MUST_CHECK result_status step_snapshot_advance(struct step_driver *driver,
					       struct step_move *move,
					       uint64_t stay_ns);
/* The next move's block, if no move has it: a STATUS_OK leaves one. */
MUST_CHECK result_status step_snapshot_block(struct step_driver *driver);
const struct step_move_request *
step_snapshot_request(const struct step_move *move);
void step_snapshot_end(struct step_driver *driver, struct step_move *move);
void step_snapshots_stop(struct step_driver *driver);
/* Begun, advanced to its end and ended; the context is context_free's from this call on. *moved_bytes_out: the bytes
 * of a move that ended well. */
MUST_CHECK result_status step_snapshot_move(
	struct step_driver *driver, const struct step_move_request *request,
	bool is_growing_only, uint64_t *moved_bytes_out);

/* step_beside_graphs_prepare's graphs of program, a text step's second form; NULL: it runs eager, or it is none. */
const uint32_t *step_beside_graphs_of(const struct step_driver *driver,
				      const struct execution_program *program);

/* step.c's parts of a step, which step_pipeline.c shares (block: a staging block of the driver's layout). */
/* Side copies for the driver's row hand-offs (step.c), once, before any step: a hand-off whose staging holds at least
 * region_least_bytes takes a mailbox region on its two cards, and its copies of at least copy_least_bytes leave the
 * cards' streams; a backend without them, or a card that refuses its mailbox, keeps them there. The ordinary
 * pipeline's start calls it (step.h's side copies: regions and copies of STEP_SIDE_LEAST_BYTES or more for LARGE,
 * every copy of such a hand-off for ALL). */
#define STEP_SIDE_LEAST_BYTES \
	(1ull                 \
	 << 20u) /* a prefill step's row hand-off: a decode step's copies are smaller */
void step_side_copies_open(struct step_driver *driver,
			   uint64_t region_least_bytes,
			   uint64_t copy_least_bytes);
MUST_CHECK result_status step_copy_begin(struct step_driver *driver,
					 uint32_t card, uint64_t arena,
					 unsigned char *staging,
					 uint64_t byte_count, bool is_download);
MUST_CHECK result_status
step_hand_off_copies(struct step_driver *driver, unsigned char *block,
		     uint32_t index, const struct step_row_record *rows,
		     uint32_t row_count, bool is_download);
/* n-gram row ids of row_count rows from rows[first_row] on, from committed history and the rows in front of each in
 * rows: table_count * rows_per_token a row */
MUST_CHECK result_status step_row_ids(const struct step_driver *driver,
				      const struct step_row_record *rows,
				      uint32_t first_row, uint32_t row_count,
				      uint64_t *row_ids_out);
/* step_ahead.c, both nothing without step_engram_ahead. A step's rows, or the expected ones, are what the driver's
 * staging holds from here on. */
void step_rows_staged(struct step_driver *driver, const uint64_t *row_ids,
		      uint32_t row_count);
/* Behind the launches of the step of rows, before its wait: the expected chunk's n-gram rows into the driver's
 * staging, once the step's own are on every card. */
MUST_CHECK result_status step_ahead_gather(struct step_driver *driver,
					   const struct step_row_record *rows,
					   uint32_t row_count);
/* A card's n-gram rows gathered from row_ids into its staging in block (the TP coordinator's steps: at submit, behind
 * the step in flight). */
MUST_CHECK result_status step_card_gather(struct step_driver *driver,
					  struct engram_step *engram_step,
					  unsigned char *block,
					  const uint64_t *row_ids,
					  uint32_t row_count, uint32_t card);
/* A card's step area and n-gram rows go up from block, the rows first gathered there from row_ids where it gathers
 * (once a step: a card visited again puts the same bytes up again). */
MUST_CHECK result_status step_card_begin(struct step_driver *driver,
					 struct engram_step *engram_step,
					 unsigned char *block,
					 const uint64_t *row_ids,
					 uint32_t row_count, uint32_t card,
					 bool gathers);
/* Step I/O (engram_step.h): every table's blocks of the step's rows read at once, as soon as the row ids are known;
 * the rows land in the staging of the first card that reads each table. OK at once without step I/O. */
MUST_CHECK result_status step_engram_issue(const struct step_driver *driver,
					   struct engram_step *engram_step,
					   unsigned char *block,
					   const uint64_t *row_ids,
					   uint32_t row_count);
void step_block_write(unsigned char *block, uint64_t sequence,
		      const struct step_row_record *rows, uint32_t row_count);
/* A wide program's views of the step (model_program.h) into block at the driver's view staging: the same views on every
 * card that has any, so written once a step. */
void step_views_write(const struct step_driver *driver,
		      const struct execution_program *program,
		      unsigned char *block, uint64_t sequence,
		      const struct step_row_record *rows, uint32_t row_count);
/* Those views go up from block to card, one copy: a card's views lie one behind the other. None: nothing. */
MUST_CHECK result_status step_views_begin(
	struct step_driver *driver, const struct execution_program *program,
	unsigned char *block, uint32_t card);
/* The result area in block, taken if it answers step sequence and its rows (step.h). */
MUST_CHECK result_status step_result_take(struct step_driver *driver,
					  const unsigned char *block,
					  uint64_t sequence,
					  const struct step_row_record *rows,
					  uint32_t row_count,
					  struct step_row_result *results_out);
/* step_experts.c's: expert pause index of the step's row_count rows (model_program.h). */
MUST_CHECK result_status step_experts_pause(struct step_driver *driver,
					    uint32_t index, uint32_t row_count);
/* A front step's results (model_program.h): no token and +0 for each row. */
void step_front_results(uint32_t row_count,
			struct step_row_result *results_out);
/* step.h's refusal of a step's arguments, logged; OK when it is accepted. */
MUST_CHECK result_status step_rows_check(struct step_driver *driver,
					 const struct step_row_record *rows,
					 uint32_t row_count, bool has_results);
/* The thin program of the fewest rows that holds row_count, or for a front step a wide program of exactly row_count
 * rows, and its graphs (NULL: eager); NULL if none. */
const struct execution_program *
step_program_of(const struct step_driver *driver, uint32_t row_count,
		bool is_front, const uint32_t **run_graphs_out);
/* Resolve the base row shape, then its image alternative if any row is typed IMAGE. Image alternatives are eager;
 * the returned program and graphs are captured in each pipeline slot, never changed globally for a step. */
const struct execution_program *
step_program_for_rows(const struct step_driver *driver,
		      const struct step_row_record *rows, uint32_t row_count,
		      const uint32_t **run_graphs_out);
/* Select an attached immutable table by actual slot index. A default driver returns base unchanged. */
const struct execution_program *
step_flight_program(const struct step_driver *driver,
		    const struct execution_program *base, uint32_t bank,
		    const uint32_t **run_graphs_out);
/* Optional startup companion map: enqueue each complete pair before processing either outgoing boundary. */
MUST_CHECK result_status step_companions_run(
	struct step_driver *driver, const struct execution_program *program,
	const uint32_t *run_graphs, const struct step_row_record *rows,
	uint32_t row_count, struct step_row_result *results_out);
/* Same group schedule into a caller-owned flight block, leaving result parsing to its finish. Caller owns all
 * cards exclusively, has uploaded this flight's step/views/settings, and drains every card before reusing state. */
MUST_CHECK result_status step_companions_enqueue(
	struct step_driver *driver, const struct execution_program *program,
	const uint32_t *run_graphs, const struct step_row_record *rows,
	uint32_t row_count, unsigned char *block);
/* Split pipeline only. Caller owns its side's cards. Prefix downloads remain in block until tail retirement;
 * tail uploads them before its first launch. split_segment is a complete companion-group boundary. */
MUST_CHECK result_status step_companions_prefix_enqueue(
	struct step_driver *driver, const struct execution_program *program,
	const uint32_t *run_graphs, const struct step_row_record *rows,
	uint32_t row_count, unsigned char *block, uint32_t split_segment);
MUST_CHECK result_status step_companions_tail_enqueue(
	struct step_driver *driver, const struct execution_program *program,
	const uint32_t *run_graphs, const struct step_row_record *rows,
	uint32_t row_count, unsigned char *block, uint32_t split_segment);
/* The rows' tokens join the host history and counts. */
void step_history_commit(struct step_driver *driver,
			 const struct step_row_record *rows,
			 uint32_t row_count);
/* step_pipeline.c: its workers end and give the cards back to the driver's thread; its memory is freed with the
 * driver's staging (staging_is_read: some copy may still read it). Accepts a driver without a pipeline. */
void step_pipeline_stop(struct step_driver *driver);
void step_pipeline_free(struct step_driver *driver, bool staging_is_read);
#if CHECKING_HOOKS_ENABLED
/* Tests only: pipeline slot index's step I/O record (NULL: gathers) and its staging block, so that a test can leave a
 * slot issued with a read in flight at teardown, which the pipeline's own cards never do (they wait on every table a
 * step issued). Without a pipeline or past its depth: STATUS_INVALID_ARGUMENT, and the outputs stay untouched. */
MUST_CHECK result_status step_pipeline_slot_record(
	const struct step_driver *driver, uint32_t slot_index,
	struct engram_step **engram_step_out, unsigned char **block_out);
#endif
/* No step in flight: true without a pipeline. */
bool step_pipeline_is_idle(const struct step_driver *driver);
/* Whether each card has a worker that alone launches on it (no companion groups, no overlap). */
bool step_pipeline_has_card_workers(const struct step_driver *driver);
/* The card's copies of one checkpoint, launched on its stream by the thread that owns the card; no wait. */
MUST_CHECK result_status step_checkpoint_launch(struct step_driver *driver,
						uint32_t card,
						struct step_checkpoint saved,
						bool is_restore);
/* Whether a step in flight holds a row of the session; the submitting thread's question. */
bool step_pipeline_has_session(const struct step_driver *driver, uint32_t slot);
/* Step sequence still in flight: false without a pipeline. */
bool step_pipeline_holds(const struct step_driver *driver, uint64_t sequence);
/* step.h's mirror ranges: a front step's rows extend their sessions' ranges; a step of other rows takes the range of
 * each of its sessions, behind which its own rows lie, as (slot, from, to) triples into syncs_out (at most a triple a
 * session slot), and empties it. The triples taken. */
uint32_t step_mirror_ranges(struct step_driver *driver,
			    const struct step_row_record *rows,
			    uint32_t row_count, uint32_t *syncs_out);
/* step_sessions.c: the deferred hand-offs' entries of the positions from .. to - 1 of a session slot, from the card
 * they leave to each card they go to, in pieces through the session block. The calling thread owns those cards. */
MUST_CHECK result_status step_mirror_sync(struct step_driver *driver,
					  uint32_t session_slot, uint32_t from,
					  uint32_t to);

#endif
