/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* SOURCE ONLY: the engine's records (scheduler.c), which scheduler_sessions.c shares; one engine's, guarded as
 * noted. */
#ifndef SCHEDULER_INTERNAL_H
#define SCHEDULER_INTERNAL_H

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <sys/types.h>

#include "front_end_seam.h"
#include "engine/runtime/step/step.h"
#include "scheduler_stats.h"

#include "engine/runtime/speculation/draft_lookup.h"
#include "serving_cursor.h"

#define EVENT_CAPACITY \
	256u /* events queued for the front end: one step's at most, many times */
#define DRAWING_ROWS \
	1u /* a pipeline's step takes one session that draws: each such session flies in steps apart, but for a pair's
	    * (flight.is_pair) */
#define ENGINE_LINE_APART_BYTES \
	64u /* a cache line: members this far apart never share one */

enum slot_phase {
	SLOT_IDLE,
	SLOT_COMMANDED,
	SLOT_FINAL_QUEUED
}; /* commanded: queued or running, final not queued */

struct slot {
	uint32_t phase; /* enum slot_phase */
	uint32_t token_count; /* what the session holds, as its last final event taken said */
	bool is_cancelled;
	uint32_t request_tag; /* live until final TAKEN */
	uint32_t processed_count; /* of token_count, those the cards ran: a command may keep them */
	uint32_t decoder_from; /* a command keeping fewer tokens runs a cone first (model_program.h) */
	uint32_t reach_count; /* the kept lag counts from it (serving_cursor.h) */
	uint32_t checkpoint_count; /* prompt checkpoint's kept boundary; 0: none */
	uint32_t thin_count; /* its first tokens whose rows all ran in a thin step's forms (engine_thin_prefix) */
	struct draft_statistics
		statistics; /* last completed generation, under lock */
};

struct queued_event {
	struct generation_event event;
	uint32_t session_slot;
	uint32_t processed_count; /* of a final event: the positions its command ran */
};

/* A queued command: a generation command, or a session command (operation not 0). */
struct queued_command {
	struct generation_command_record generation;
	struct session_command session;
	struct session_clone_command clone;
	uint64_t clone_submitted_ns;
	bool restores_checkpoint;
};

/* A step in flight (a pipeline's): its rows, each owner's together in turn order. */
struct flight {
	uint64_t submitted_ns;
	uint32_t pair_first; /* first of two consecutive FULL cuts */
	uint32_t row_count, owner_count;
	uint32_t owners[FLIGHT_MOST_OWNERS];
	uint32_t taken[FLIGHT_MOST_OWNERS]; /* rows, by owner */
	uint32_t proposed
		[FLIGHT_MOST_OWNERS]; /* of them, the proposals behind its anchor, by owner */
	uint32_t proposal_tokens[FLIGHT_MOST_OWNERS][SERVING_DRAFT_MOST];
	bool drafts[FLIGHT_MOST_OWNERS]; /* indexed by owner turn */
	/* By owner turn, for BATCH (at most one owner a slot) and shared thin steps (at most four). */
	struct step_round rounds[STEP_BATCH_MOST_SLOTS];
	/* A round in several steps (draft_round_steps): the drafts verified before this one's, its own first row with
	 * them; in its first step the drafts of the whole round; whether the queue's next flight is its next step;
	 * whether a step before it refused a draft, so that its rows are nobody's */
	uint32_t drafted, round_depth;
	bool goes_on, is_void;
	bool saves_checkpoints; /* the prompts that end in it: their checkpoints ride on the step (step.h) */
	bool is_pair; /* two owners draw in it, each with proposals and a draft of its own, as a BATCH step's
		       * (description pair_users_from) */
	struct step_row_record *rows; /* the engine's row_capacity */
};

#define FLIGHT_QUEUES 2u /* the driver's and its decode lane's */

/* The steps in flight on one driver: a ring of depth, the stepping thread's alone. */
struct flight_queue {
	struct step_driver *driver;
	struct flight flights[STEP_PIPELINE_MOST];
	uint32_t depth, first, count;
	/* no flight follows on it: the last one's logits are read as it lands (engine_constraint_waits) */
	bool is_barred;
};

/* A speculating owner's proposals for the positions behind its anchor at anchor_position, whose token the cursor
 * knows: at most most of them, their count. The drafter seam: scheduler.c's lookup drafter, the checkpoint's own draft
 * (the device draft, stage 2) behind it next, and a test's scripted drafter in its place before any command. */
typedef uint32_t (*engine_draft_function)(struct inference_engine *engine,
					  const struct command_cursor *cursor,
					  uint32_t anchor_position,
					  uint32_t most,
					  uint32_t *proposals_out);

#define SERVING_BATCH_COST_ROWS \
	(STEP_BATCH_MAXIMUM_SESSIONS * (SERVING_DRAFT_MOST + 1u))

struct inference_engine {
	struct step_driver *driver;
	struct engine_description_record description;
	struct step_row_result *results; /* row_capacity: a landing step's */
	engine_draft_function
		draft; /* with speculative_depth: the stepping thread's */
	struct draft_lookup *
		lookups; /* [session slot] with speculative_depth, else NULL: the stepping thread's */
	pthread_t thread;
	struct draft_policy_record
		draft_policy, /* pinned at create (draft_learned_acceptance: its table learned) */
		lone_policy; /* draft_policy_lone of it: a lone session's cut rounds under the cost objective */
	/* draft_learned_acceptance: the given table (the prior) and the outcomes of reached device drafts a cell */
	uint32_t acceptance_prior[DRAFT_SAMPLING_MODES]
				 [DRAFT_CALIBRATION_POSITIONS]
				 [DRAFT_CONFIDENCE_BINS];
	uint32_t learned_reached[DRAFT_SAMPLING_MODES]
				[DRAFT_CALIBRATION_POSITIONS]
				[DRAFT_CONFIDENCE_BINS];
	uint32_t learned_matched[DRAFT_SAMPLING_MODES]
				[DRAFT_CALIBRATION_POSITIONS]
				[DRAFT_CONFIDENCE_BINS];
	/* description batch_step_us: the BATCH programs' rows, fewest first, and a step's microseconds on each */
	uint32_t batch_cost_rows[SERVING_BATCH_COSTS],
		batch_cost_us[SERVING_BATCH_COSTS];
	uint32_t batch_cost_verifiers
		[SERVING_BATCH_COSTS]; /* step_batch_verifiers */
	uint32_t batch_cost_count;
	uint32_t batch_cost_prior_us[SERVING_BATCH_COSTS];
	struct draft_cost_cell
		batch_shape_costs[SERVING_BATCH_COST_ROWS + 1u]
				 [STEP_BATCH_MAXIMUM_SESSIONS + 1u];
	uint32_t most_rows;
	uint32_t wide_rows; /* the driver's wide program's (step_wide_rows), else 0 */
	uint32_t full_rows; /* its largest full program's (step_full_rows), else 0 */
	uint32_t row_capacity; /* the most rows a step carries: most_rows, wide_rows or full_rows */
	uint32_t cone_rows; /* the driver's (step_cone_rows) with front steps, else 0 */
	uint32_t draft_positions; /* the device draft's fixed block size; 0 selects the host lookup drafter */
	/* the one session whose file is on its way (scheduler_sessions.c), the stepping thread's; NULL: none */
	struct file_move {
		struct command_cursor *cursor;
		struct step_move *move;
		struct session_transfer *transfer;
		uint64_t began_ns;
		bool is_behind; /* the turn is the others': until a step lands or an image's turn ends */
	} file_move;
	int event_descriptor;
	bool is_batch; /* explicit BATCH driver: one eager flight, up to64 causal rows */
	pthread_mutex_t lock; /* guards everything below */
	uint64_t metrics_steps, metrics_prefill, metrics_generated;
	pthread_cond_t wake; /* the stepping thread waits on it */
	uint64_t wakes; /* the calls of engine_woken: it sleeps only while none came since its turn began */
	struct queued_command *commands;
	struct slot *slots;
	/* [session slot], sized at create like slots */
	uint64_t *slot_generations;
	bool *slot_read_leased;
	struct session_clone_metrics *clone_metrics;
	uint32_t *slot_taken; /* the rows a flight takes while flight_taken_off plans it; 0 between flights */
	struct step_row_record
		*expected_rows; /* next_chunk_named's, as many as a step's */
	struct command_cursor
		*cursors; /* worker-private fixed per-slot records */
	uint64_t admissions; /* generation commands taken so far: the next one's admitted */
	struct draft_statistics
		statistics; /* completed generation commands, protected by lock */
	struct flight_queue steps; /* the driver's */
	/* its decode lane's (step.h's step_lane_attach; a NULL driver: none): while a prompt is read
	 * (lane_takes_decoders) every step of an owner past its prompt, one owner a step, and steps takes the prompts'
	 * alone; else steps takes them all */
	struct flight_queue lane;
	uint32_t lane_beside; /* the lane's steps in flight at most while steps holds one */
	struct engine_stats
		live; /* protected by lock; retained independently of diagnostics */
	struct engine_stats
		worker_live; /* stepping thread's counters, published at existing lock boundaries */
	uint32_t command_first,
		command_count; /* a ring of session_slot_count commands */
	uint32_t event_first, event_count;
	uint32_t next_slot;
	uint32_t chat_next_slot,
		chat_chunks; /* prefill_chat_turns: the prompts' own turn, and the chunks since one had it */
	uint32_t next_image_slot; /* image queues: behind the slot whose image was queued last */
	uint32_t head_chunks_in_row; /* prefill_decode_every: the prompt head's chunk steps since a decoding step */
	uint32_t prefill_chunk_limit; /* current flight's exact whole-granule cap; zero: the original plan */
	/* Sliced prefill: extra turns and chunk visits leave the next due decode turn alone. */
	uint32_t decode_next_slot;
	/* Sliced prefill without a prompt head: the prompts' chunk round, which a decode round leaves alone. */
	uint32_t chunk_next_slot;
	uint32_t lead_chunks_in_turn; /* prefill_lead_chunks: the lead prompt's chunks in its current turn */
	uint32_t decode_rounds_left; /* remaining ordinary rounds in a sliced-prefill burst */
	uint32_t head_bypass_steps; /* prefill_order_wait: the steps of a head other than the oldest prompt in a row */
	/* The sessions of a full BATCH step, up to STEP_BATCH_EXTENDED_SESSIONS: a row each, and with the device's
	 * draft a draft walk (step_batch_sessions). Each one that draws may ask for a draft, so with one more a step
	 * could come that no program holds, which ends every request. More slots than these take turns. */
	uint32_t batch_step_sessions;
	uint64_t head_chunk_turns; /* the head chunks taken under a shortest order (command_cursor.head_chunk_turn) */
	/* BATCH with more slots than a step takes sessions (batch_seats): its steps so far, and by slot the last one
	 * it had a row in */
	uint64_t batch_steps, batch_seated_at[STEP_BATCH_MOST_SLOTS];
	result_status failure; /* shared driver poison; protected by lock */
	uint32_t depth; /* steps in flight at most: the driver's pipeline */
	struct queued_event events[EVENT_CAPACITY];
	bool metrics_enabled; /* protected by lock; only iteration accounting opts in */
	bool is_ending;
	/* no flight follows a prompt's last row until its checkpoint is copied: where it does not ride on the step */
	bool checkpoint_barrier;
	bool chat_half; /* prefill_chat_turns: the chunk being taken holds half a wide chunk's rows at most */
	/* engine_submit_forced's continuation, NULL for every other command: written under the lock by a forced submit
	 * and by its command's end, read by the stepping thread. The two gaps, never written, keep every other byte 64
	 * or more from it: every member before it and the arrays engine_open lays after the struct (the queued commands
	 * first). So the cache line it lies on, which no thread writes while no forced command runs, holds nothing else
	 * at any alignment the engine is allocated at (b6's rule); appended, it moves no member. */
	unsigned char forced_apart[ENGINE_LINE_APART_BYTES];
	const struct engine_forced_continuation *forced;
	unsigned char forced_apart_after[ENGINE_LINE_APART_BYTES];
	/* [behind]: the cone's decoder layers whose output of a row behind rows before one that needs them all is read
	 * (engine_cone_layers_fill), below the model's cone rows; 0 beyond. Appended, it moves no member. */
	uint8_t cone_layers_of_behind[STEP_WIDE_MOST_ROWS];
	struct engine_model_numbers
		model; /* create's model numbers, copied; appended, it moves no member */
	/* engine_idle_call's, under the lock: the function the stepping thread runs at its next idle point and its
	 * context (NULL: none asked), whether it began and ended, its status, and the condition (monotonic clock) its
	 * caller waits on. Appended, it moves no member. */
	engine_idle_function idle_function;
	void *idle_context;
	result_status idle_status;
	bool idle_began, idle_ended;
	pthread_cond_t idle_wake;
	/* the elastic pool's admission (step.h's step_pool_need), [session slot] sized at create like slots: under the
	 * lock, the tokens each slot may reach, a running command's prompt and limit, an idle slot's kept tokens (0:
	 * none), and the slots engine_session_drop took back whose holds the next command's first step drops; the
	 * stepping thread's own copy of those it trims (pool_given_back). Appended, they move no member. */
	uint32_t *pool_reserves;
	bool *pool_dropped, *pool_trimmed;
	/* the growing reserve's (scheduler_pool.c), under the lock: whether a running command waits for room, which new
	 * ones then do too, and the first such command's slot and the tokens it waits for */
	bool pool_is_short;
	uint32_t pool_wanted_slot, pool_wanted_tokens;
	/* prefill_decode_share: when the last step landed, the last chunk step's time and a running mean of the decode
	 * rounds', each from the later of its take-off and the landing before it (0: none yet); share_left_ns: what
	 * engine_burst_rounds left over. Appended, they move no member. */
	uint64_t landed_ns, chunk_ns, round_ns, share_left_ns;
	/* prefill_decode_share beside a decode lane: when the prompts' queue last landed a step, and until when it
	 * holds its next one while a decoder is on the lane (the lane's steps then have the cards alone) */
	uint64_t steps_landed_ns, lane_pause_until_ns;
	float *constraint_logits; /* a row's, the stepping thread's (scheduler_constraint.c); NULL without row_logits */
	struct step_front *front; /* optional, borrowed from the eager driver */
};

/* Product timestamps; zero if the monotonic clock fails. No optional timing hooks. */
uint64_t engine_now_ns(void);
#if CHECKING_HOOKS_ENABLED
/* A test's: the clock engine_now_ns reads, so that what the engine decides by time follows the test's launches and not
 * the machine's load; set while no engine is open; NULL: the system's */
extern uint64_t (*engine_clock_seam)(void);
#endif
/* With engine lock held, publish worker-owned fixed records at an existing boundary. */
void engine_live_publish(struct inference_engine *engine);
/* Worker only: records one successfully landed step without taking a lock. */
void engine_live_iteration(struct inference_engine *engine);
void engine_live_step(struct inference_engine *engine,
		      const struct step_row_record *rows, uint32_t row_count,
		      uint64_t submitted_ns);
/* The decode rounds behind a chunk: at least rounds (0: one), and as many of round_ns as leave chunk_ns the rest of its
 * and their time together but share percent; at most PREFILL_DECODE_MOST_ROUNDS, however many rounds are. The part of a
 * round that did not fit stays in *left_ns for the next chunk, so the share holds on average. */
uint32_t engine_burst_rounds(uint32_t rounds, uint32_t share, uint64_t chunk_ns,
			     uint64_t round_ns, uint64_t *left_ns);
/* Mode 3 only, after admission and the cap beside a writer. */
void engine_upper_plan(const struct inference_engine *engine,
		       struct command_cursor *cursor);
/* The next FULL cut that can run with the first in one submission, or zero. */
uint32_t engine_pair_second(const struct inference_engine *engine,
			    const struct command_cursor *cursor,
			    uint32_t first);
/* The row limit when filling a BATCH step with prompt rows. */
uint32_t engine_prompt_batch_limit(const struct inference_engine *engine,
				   const struct command_cursor *cursor);
/* The full step of a lone cold prompt, or zero to keep its ordinary cut. */
uint32_t engine_cold_chunk_rows(const struct inference_engine *engine,
				const struct command_cursor *cursor,
				uint32_t rows);
/* Exact plan: only whole-granule chunks obey prefill_chunk_limit; the reference tail retains its own forms. */
uint32_t engine_exact_chunk_rows(const struct inference_engine *engine,
				 enum program_kind kind, uint32_t rows,
				 bool has_tail);

/* Worker-private draft allocation for an already selected set of owners. caps is indexed by owner turn;
 * UINT32_MAX leaves its local policy in charge. No driver call or allocation. */
void engine_draft_depths(struct inference_engine *engine,
			 const struct flight *flight, const uint32_t *taken,
			 uint32_t row_count, uint32_t *caps);
/* a landed step of the BATCH program index: its cost, and those of the programs hardly any step took yet */
void engine_batch_cost_learned(struct inference_engine *engine, uint32_t index,
			       uint64_t elapsed_ns);

/* scheduler.c's: an event queued, waiting for room (false once the engine ends); the driver's failure noted; the oldest
 * flight landed. */
bool engine_event_queued(struct inference_engine *engine, uint32_t session_slot,
			 struct generation_event event,
			 uint32_t processed_count);
void engine_driver_failed(struct inference_engine *engine,
			  result_status status);
/* The engine's first failure, set under its lock and written to stderr in every build (a later one is kept out). */
void engine_failure_note(struct inference_engine *engine, result_status status);
void engine_flight_landed(struct inference_engine *engine,
			  struct flight_queue *queue);
/* Something that the stepping thread looks at has changed, the lock held: it wakes, or, amid a turn that gave up the
 * lock after its look, takes another turn before it sleeps. Whoever signals wake does it here. */
static inline void engine_woken(struct inference_engine *engine)
{
	engine->wakes++;
	(void)pthread_cond_signal(&engine->wake);
}
#if CHECKING_HOOKS_ENABLED
/* A test's: the stepping thread calls it with the lock open between its looks and its sleep; NULL: nobody's */
extern void (*engine_sleep_seam)(struct inference_engine *engine);
/* A test's: every session drafts as a lone one does, so that its rounds are cut on the decode lane too, which none is
 * alone on */
extern bool engine_lone_seam;
#endif
/* Whether a step is in flight on either queue, and with one: the oldest of the two queues that ends first lands. */
static inline bool engine_has_flights(const struct inference_engine *engine)
{
	return engine->steps.count != 0 || engine->lane.count != 0;
}
void engine_next_landed(struct inference_engine *engine);
/* With a step of steps in flight: one step towards none, a landing or a take-off of the decode lane, which goes on. */
void engine_steps_draining(struct inference_engine *engine);
/* scheduler_flights.c's: the elastic pool gives back what the slots engine_session_drop took back held, and those of
 * the commands that wait past what they keep, while no step of theirs is in flight (a command's first step, a session
 * command); OK without a pool; the engine's failure once it failed, the cards left alone. filled_slot's load or fork
 * begins now: it trims its slot itself, to what it puts there, and takes nothing back that it needs (STEP_NO_SESSION:
 * none). */
MUST_CHECK result_status engine_pool_drops_given_back(
	struct inference_engine *engine, uint32_t filled_slot);
/* scheduler_requests.c's, the lock held: whether session_slot reaching token_count tokens fits each card beside every
 * other slot's reserve (ENGINE_ROOM_FITS), the busy ones' (ENGINE_ROOM_RECLAIM) or none (ENGINE_ROOM_WAIT). */
bool engine_pool_room(const struct inference_engine *engine,
		      uint32_t session_slot, uint32_t token_count,
		      enum engine_room beside);
/* scheduler_pool.c's, the lock held: the tokens a command of that prompt and limit reserves at first. */
uint32_t engine_pool_reserve(const struct inference_engine *engine,
			     uint32_t prompt_tokens, uint32_t limit);
/* The running commands' reserves moved on before the next step (pool_growth_tokens), the stepping thread's, the lock
 * held on entry and on return. True: it did something that takes another look (the lock was let go). */
bool engine_pool_advanced(struct inference_engine *engine);
/* A paused command's pages in the host's memory freed. */
void engine_pool_pages_freed(struct command_cursor *cursor);
/* scheduler_sessions.c's: a session's bytes to or from a file, from its offset on (step.h's step_bytes_function with
 * the transfer as its context: pieces in any order, several at once; an interrupted call goes on). It lies in memory
 * of its own and has its own descriptor of the file, since a call into a disk that does not answer may outlive the
 * command (step.h's step_move_request). NULL: no memory or no descriptor. */
struct session_transfer {
	int descriptor;
	bool is_write;
	bool has_digest; /* the bytes' digest stands behind them */
	off_t from; /* below 0: the file takes nothing */
	_Atomic uint64_t bytes, digest; /* of the pieces moved */
	atomic_bool is_damaged; /* a load's bytes have another digest */
	atomic_bool
		has_failed; /* the system refused a call: without it a move that fails had no answer */
};
struct session_transfer *engine_transfer_made(int descriptor, bool is_write,
					      bool has_digest);
void engine_transfer_freed(void *transfer);
bool engine_transfer_piece(void *context, uint64_t byte_offset,
			   unsigned char *bytes, uint64_t byte_count);
/* A move's time limit without progress (description session_file_limit_ms). */
uint64_t engine_file_limit_ns(const struct inference_engine *engine);
/* The session whose file moves goes on (file_move), the lock not held: false when the turn is the steps' (is_beside:
 * another command has work) or its disk's. */
bool engine_session_moved(struct inference_engine *engine, bool is_beside);
/* The engine's end: that move ends without an event. */
void engine_session_move_stopped(struct inference_engine *engine);
/* scheduler_constraint.c's. Whether the command's constraint, if any, takes the token drawn (an end token before the
 * answer begins becomes the reasoning's end); then the token another is drawn instead from its row's logits, with no
 * step begun since on its queue; or the command set back to that row, to run it again as the last in flight there. */
MUST_CHECK bool engine_constraint_takes(struct command_cursor *cursor,
					uint32_t end_token, uint32_t *token);
MUST_CHECK result_status engine_constraint_redrawn(
	struct inference_engine *engine, struct command_cursor *cursor,
	bool on_lane, uint32_t row, int32_t position,
	struct step_row_result *result);
void engine_constraint_set_back(struct command_cursor *cursor,
				const struct step_row_record *row);
/* Whether a step with the command's row at position is to be the last in flight on its queue, so that its logits are
 * there when it lands: a row run again, or one that draws the answer's first token. */
bool engine_constraint_waits(const struct command_cursor *cursor,
			     uint32_t position);
/* row_logits_on_flag: the STEP_ROW_WHOLE of the command's row at position: where it waits (above), on every row behind
 * the first token drawn again (an answer that strays once may again) and, with runs_once (no row runs again there), on
 * every row of the answer */
uint32_t engine_constraint_flag(const struct inference_engine *engine,
				const struct command_cursor *cursor,
				uint32_t position, bool runs_once);
/* scheduler_sessions.c's: a session command once no step is in flight, the oldest flight landing first. */
void engine_session_advanced(struct inference_engine *engine,
			     struct command_cursor *cursor);

#define OK STATUS_OK

/* The model's kept granule less 1 (create's numbers; a power of two: the mask of a kept count's remainder) */
static inline uint32_t engine_kept_mask(const struct inference_engine *engine)
{
	return engine->model.kept_granule - 1u;
}
/* Its kept lag less 1, the cone margin: a prompt's rows past its last cone rows that are no front rows */
static inline uint32_t engine_cone_margin(const struct inference_engine *engine)
{
	return engine->model.kept_lag - 1u;
}
#define PREFILL_CONE_UNTRIMMED \
	3u /* prefill_cone_skip: 1's cone, the wide trunk products every row (51cd081's 1) */
#define EXACT_PLAN_GRANULE \
	256u /* the exact plan (exact_chunk_rows_of): the reference ladder's middle program */

/* prefill_dead_halves (front_end_seam.h): the exact plan's full chunks of whole STEP_FULL_GRANULE_ROWS-row
 * granules (a 320-row tail program's are not) lie before a tail of at least EXACT_PLAN_GRANULE rows, so each one's
 * last row lies at least EXACT_PLAN_GRANULE - kept rows before its prompt's cone end's last row (cone_end_of). */
_Static_assert(EXACT_PLAN_GRANULE == STEP_FULL_GRANULE_ROWS,
	       "a full chunk of whole granules lies before a tail");

struct generation_command_record;
/* scheduler_flights.c's, with the lock held: the command's first position in its slot. The tokens it keeps, unless they
 * are fewer than the session's decoder state needs and it brings too few new ones for a cone of its own: then it runs
 * the session's history again from where a cone fits, or from 0 where the windows no longer reach that far back. The
 * tokens before that position are the ones a request reuses: what the statistics and the usage say. */
uint32_t engine_cone_start(const struct inference_engine *engine,
			   const struct slot *slot,
			   const struct generation_command_record *command);
bool is_cancelled(struct inference_engine *engine, uint32_t session_slot);
uint32_t command_end(const struct generation_command_record *command);

/* The BATCH head's shared chunk, or zero to keep its own program. A forecast only fills the rows. */
uint32_t engine_batch_shared_chunk(struct inference_engine *engine,
				   uint32_t head, struct flight *flight,
				   bool forecast);

/* A shortest-first prompt order's candidate (scheduler_flights.c prompt_order_pick): its prompt's granules left and in
 * all, its command's turn, its last head chunk's turn (command_cursor.head_chunk_turn; 0: none yet). */
struct prompt_candidate {
	uint32_t left, total;
	uint64_t admitted, head_chunk_turn;
};
/* Prompts left within the fewest-left one's plus the smaller of its whole length over this divisor and its left (at
 * least a wide chunk) share chunks round-robin under PREFILL_ORDER_SHORTEST and PREFILL_ORDER_SHORT_ROWS (owner, 4 Nov
 * 2026: concurrent prefills are never serialised; none goes ahead of a prompt with fewer left outside the band). */
#define PREFILL_TIE_BAND_DIVISOR 8u
uint32_t prompt_order_pick(const struct prompt_candidate *candidates,
			   uint32_t count, uint32_t band_least,
			   bool serial_ties);

#endif
