/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * front_end_seam.h: how anything that serves requests talks to the engine.
 *
 * Contract:
 *   - A front end (the OpenAI-compatible server is the first) never touches a card, a kernel or the pack's
 *     weights. What it needs from the pack and the model is handed over once by engine_describe. It turns
 *     a request into token ids and hands the engine ONE fixed-size command; the engine answers with a stream of
 *     fixed-size events. No text crosses this seam. Optional immutable image records carry prepared BF16 patches and
 *     their typed token spans; the worker encodes them on card 0 before the request's text prefill.
 *   - A command names a session slot and how many of that session's tokens are kept: everything after them is
 *     forgotten, the new tokens are read, then generation runs. Keeping a prefix is how prefill caching works;
 *     the front end decides what matches, the engine truncates and continues. A kept count at the slot's prompt
 *     checkpoint may exceed the ordinary lag: the engine first restores its window rows (step.h).
 *   - With a description's front_steps set, a prompt's rows before its last cone rows (the driver's programs',
 *     step_cone_rows) and the cone margin (the model's kept lag less 1) run as front steps (model_program.h): the
 *     same answers, sooner. A command that keeps fewer tokens than its session's decoder state needs (after a
 *     snapshot's load or a cut-short prompt) and brings too few new ones for a cone of its own first reads the
 *     session's own tokens again from where one fits (serving_cursor.h).
 *   - With a description's speculative_depth set, the engine decodes speculatively. The driver selects its device
 *     draft where it has one, otherwise prompt lookup. Device proposals use their round's next anchor and a
 *     confidence-table prefix maximizing estimated saved time, using the latest returned scores before the next
 *     tail is scheduled. Periodic depth-one probes refresh skipped tails and bound lookup takeover; the device draft
 *     has no rejection cooldown. Lookup alone retains adaptive depth and its cooldown. A command's row that draws (its
 *     prompt's last, then the token it drew last: the anchor) goes in one step with up to speculative_depth tokens
 *     that its drafter proposes for the positions behind it (prompt lookup: what followed the latest earlier
 *     occurrence of the longest suffix of lookup_ngram_most down to lookup_ngram_least of the session's tokens), each
 *     row's token drawn by the sampler. The draws are the command's tokens up to the first whose row before it
 *     carried another token than the draw, or the end token (keyed match), and only their rows join what the session
 *     holds: the events, and the tokens kept, are those of steps of one drawing row for every seed. The limit, the
 *     context's end fall between a round's tokens; cancellation is checked between rounds. Rejected rows leave state
 *     past what the session holds, which the next rows write again before any reads it; a later command keeps a
 *     prefix at most the model's kept lag behind its slot's reach (serving_cursor.h), which leaves room for them.
 *   - The sampler settings are data in the command: nothing is prepared ahead. engine_submit copies the
 *     record. The token ids and optional image records are borrowed: they stay valid and unchanged until the
 *     final event of the command has been taken.
 *   - Every generated token is one TOKEN event, the end token included; the end token is the model's, reported by
 *     engine_describe. Every command ends with exactly one final event (any kind but TOKEN), and a command
 *     that reaches the end token on its last allowed step ends at the end token. Every event carries the number
 *     of tokens the session holds after it. The context limit bounds the positions read: the token drawn at the
 *     last position is the last one, FINISHED_AT_LIMIT behind it. Four-session commands stop one read
 *     earlier so prompt plus drawn tokens stay within the admitted short context.
 *   - After a final event the session holds the first session_token_count tokens of the kept, the new and the
 *     generated tokens, in that order: all of them after FINISHED_AT_END_TOKEN and FINISHED_AT_LIMIT, those read
 *     or generated up to the step boundary after CANCELLED, and after FAILED where the command failed alone; none
 *     where it was refused memory (OUT_OF_MEMORY) or the engine failed. The next command of the slot may keep at
 *     most that many.
 *   - A slot takes one command at a time: a submit before the final event of the previous one has been taken
 *     fails with STATUS_BUSY_VALUE. So submit knows what the session holds, and it refuses
 *     (STATUS_INVALID_ARGUMENT) a kept_token_count above what the cards ran of that, off the kept granule or
 *     more than the kept lag behind the slot's reach without a checkpoint at that count
 *     (serving_cursor.h), a slot the engine does not
 *     have, a command with no new token, kept and new tokens beyond the context limit, a temperature that is
 *     negative or not finite, a top_p outside (0, 1], and a reserved field that is not zero. A token id at or above
 *     the vocabulary size is found when it is read and ends the command with a FAILED event.
 *   - Commands and events cross through two bounded queues, one pair per engine. Submitting to a full command
 *     queue fails at once with STATUS_BUSY_VALUE: the front end refuses the request. When the event queue is
 *     full the engine stops stepping sessions until an event is taken: no event is ever dropped, and the engine
 *     never grows a queue.
 *   - One thread submits and cancels; one thread, the same or another, takes events. An engine serves one front
 *     end at a time. No function below blocks or touches a card.
 *   - One worker steps one driver. One session retains serial chunking; four sessions admit context<=256 with
 *     prepared thin programs and a startup row limit1/2/4. Default1 retains RR; optional2/4 take at most one next
 *     row per ready owner, in RR order, with actual live3 using program4. All selected sampler settings precede
 *     dispatch; every result is checked before any batch token is published (its token of the vocabulary, its logit
 *     a number: a row of no number is a driver failure). Numerical equivalence is unqualified.
 *     Tags must differ across live commands until
 *     final TAKEN; a duplicate in a free slot is INVALID_ARGUMENT. A driver failure poisons admission; peers
 *     receive FAILED without more driver calls. Host command finalization does not establish card retirement.
 *     Recreate only after the card owner actually drains/closes all readers and retires quarantined staging.
 *   - The two records are pinned for LP64, the only data model the engine is built for.
 */
#ifndef FRONT_END_SEAM_H
#define FRONT_END_SEAM_H

#include <stdbool.h>
#include <stdint.h>

#include "common/status.h"
#include "engine/runtime/constraint/constrained_draw.h"
#include "engine/runtime/speculation/draft_policy.h"
#include "engine/program/program_records.h"

#define GENERATION_COMMAND_BYTES 88
#define GENERATION_EVENT_BYTES 24

struct text_tokenizer;
/* What a command's answer must stay within (json_constraint.h). Every token drawn is walked through it on the stepping
 * thread; the cards sample and draft as without it. A token that does not fit is never given out: the rows behind it
 * are forgotten and another is drawn on the host among those that fit (constrained_draw.h), from the logits of its
 * row, which the cards still hold while no later step has begun; where one has (another session's), or the step kept
 * none (row_logits_on_flag), the row runs again first, the last in flight. So an answer whose tokens all fit is the
 * one drawn without a constraint. The end token comes only behind a whole value, but a limit may cut the answer
 * before. An answer that does not keep to it (as many tokens drawn again as ANSWER_CONSTRAINT_FREE_REDRAWS and one in
 * ANSWER_CONSTRAINT_TOKENS_A_REDRAW of its tokens), or for which no token is found (constrained_draw.h), ends as
 * failed with STATUS_UNSUPPORTED, no fault of the engine. The caller makes it for one command, walk at the answer's
 * beginning, and takes it back with the final event. */
#define ANSWER_CONSTRAINT_FREE_REDRAWS 64u
#define ANSWER_CONSTRAINT_TOKENS_A_REDRAW 8u
struct answer_constraint {
	const struct constrained_vocabulary *vocabulary;
	struct json_walk *walk, *next; /* of one constraint */
	uint32_t reasoning_end_token; /* the answer begins behind it, which an end token drawn before it becomes */
	bool is_reasoning; /* it is still to come; false: the answer begins at once */
	uint32_t tokens; /* the answer's so far */
	uint32_t redraws,
		reruns; /* of them, those drawn again; of those, after their row ran again */
	uint64_t redraw_ns; /* the stepping thread's time for them: the row's logits read, and the draws */
};

struct generation_command_record {
	const uint32_t
		*new_token_ids; /* read after the kept ones; at least one */
	uint64_t sampler_seed; /* a draw is keyed by seed, position and token id */
	uint32_t session_slot;
	uint32_t kept_token_count; /* tokens of the session that stay; the rest is forgotten */
	uint32_t new_token_count;
	uint32_t generated_token_limit; /* 0: read the new tokens and generate nothing */
	float sampler_temperature; /* 0 selects the highest logit, the lowest index on a tie */
	float sampler_top_p; /* 1 keeps every token */
	uint32_t request_tag; /* returned in every event of this command */
	uint32_t reserved_must_be_zero;
	uint32_t sampler_top_k; /* 0: unchanged sampler; else highest-logit k before nucleus */
	uint32_t reasoning_budget; /* 0: no forced reasoning policy; else includes the closing control token */
	uint32_t reasoning_end_token; /* actual tokenizer control ID, never inferred from output text */
	uint32_t whole_prompt_count; /* 0; else the tokens of the prompt whose first tokens, all of them front rows
				      * ending at a chunk's end (engine_shared_front), this command runs in that
				      * prompt's own steps: nothing kept, nothing generated, no images */
	const struct chat_images *
		images; /* immutable request-owned pixels; borrowed until final TAKEN */
	const struct text_tokenizer *
		reasoning_tokenizer; /* budgeted commands only; immutable until final TAKEN */
	struct answer_constraint *
		constraint; /* NULL: none; borrowed until final TAKEN, needs the description's row_logits */
};

enum generation_event_kind {
	GENERATION_EVENT_TOKEN, /* one generated token, the end token included */
	GENERATION_EVENT_FINISHED_AT_END_TOKEN, /* final: the model's end token was generated */
	GENERATION_EVENT_FINISHED_AT_LIMIT, /* final: the limit of the command or of the context */
	GENERATION_EVENT_CANCELLED, /* final: engine_cancel ended it */
	GENERATION_EVENT_FAILED, /* final: status says why; engine_failure says whether it ends the engine too */
	GENERATION_EVENT_KIND_COUNT
};

struct generation_event {
	uint32_t request_tag;
	uint32_t event_kind; /* enum generation_event_kind */
	uint32_t token_id; /* of a TOKEN event; 0 in every other */
	uint32_t session_token_count; /* tokens the session holds after this event */
	uint32_t status; /* result_status: STATUS_OK except in a FAILED event */
	float logit; /* of a TOKEN event's token, as the head computed it; else 0 */
};

_Static_assert(
	sizeof(struct generation_command_record) == GENERATION_COMMAND_BYTES,
	"the command record changed size: every front end is built on it");
_Static_assert(sizeof(struct generation_event) == GENERATION_EVENT_BYTES,
	       "the event record changed size: every front end is built on it");

/* A slot's state to or from a file between its generation commands (a snapshot, step.h): saved for the session's
 * first token_count tokens (at most those the cards ran), or loaded with token_ids as the tokens the session then
 * holds, reach_count as its reach and decoder_from as its actual decoder boundary. A slot's reach is the largest
 * row position plus one its cards wrote, including rejected proposals and device draft positions, since a command
 * last kept none. A loaded snapshot supplies the saving slot's reach; a kept prefix counts back from that reach
 * (serving_cursor.h), for its window ring
 * may hold rows of positions beyond what the session holds. The file is the front end's: the engine writes or reads
 * it from its offset on and never closes it; the last eight bytes it writes are the digest of those before them
 * (stream_digest.h), and a load of bytes with another fails with STATUS_CORRUPT_PACK. The command takes the slot as a
 * generation command does, waits for every step in flight, and ends with one final event: FINISHED_AT_LIMIT, or
 * FAILED with the status (a failed save leaves the session as it was, a failed load empty). One file moves at a time;
 * the other sessions' steps go on while its disk is slower than the cards, and one that does not answer at all fails
 * its own command, with STATUS_BUSY_VALUE after session_file_limit_ms, or at once beside as many such files as the
 * driver keeps (step.h's session moves), and the files that wait behind it then end as cancelled. The front end may
 * close the file with the final event. A cancel ends a command whose file has not begun to move as a failed one, but
 * CANCELLED, and leaves a file on its way alone. */
enum session_operation {
	SESSION_SAVE = 1,
	SESSION_LOAD = 2,
	SESSION_CLONE = 3 /* submitted only through engine_session_clone */
};
struct session_command {
	const uint32_t *
		token_ids; /* a load's, borrowed until its final event is taken; NULL for a save */
	int descriptor;
	uint32_t session_slot;
	uint32_t token_count;
	uint32_t operation; /* enum session_operation */
	uint32_t request_tag;
	uint32_t reach_count; /* a load's: token_count to the context limit; a save's 0 */
	uint32_t reserved_must_be_zero;
	uint32_t decoder_from; /* a load's actual decoder boundary, at most the context limit; a save's 0 */
};

enum session_clone_source {
	SESSION_CLONE_ORDINARY = 0,
	SESSION_CLONE_CHECKPOINT = 1
};

/* An idle source read lease and independent idle destination, checked atomically against their current generations.
 * The caller proves canonical-prefix/owner eligibility; the engine derives actual reach/decoder/checkpoint metadata.
 * No source cursor, sampler, adaptive draft state or mutable arena storage is shared. */
struct session_clone_command {
	uint64_t source_generation, destination_generation;
	uint32_t source_slot, destination_slot;
	uint32_t token_count, source_kind;
	uint32_t request_tag, reserved_must_be_zero;
};

struct session_clone_metrics {
	uint64_t byte_count; /* physical ranges, including mirrors and an actual checkpoint */
	uint64_t copy_ns; /* submission through every card's completion, with flights already drained */
	uint64_t wait_ns; /* admission/queue/flight-drain time before the copy */
};

/* Idle-slot metadata after the final event is taken. A checkpoint is local to the slot, is replaced after a prompt
 * completes, and is invalidated by a snapshot load; snapshots carry the ordinary ring and decoder boundary only. */
struct session_state {
	uint32_t reach_count;
	uint32_t decoder_from;
	uint32_t checkpoint_count; /* 0: none; else a kept-granule boundary before the prompt's last row */
	uint32_t thin_count; /* its first tokens whose rows all ran in a thin step's forms (engine_thin_prefix) */
	uint64_t generation; /* changes on each accepted mutating admission; never a request tag */
	struct session_clone_metrics
		clone; /* last clone, cleared on a later mutating admission */
};

/* The pointers stay valid, and what they point at unchanged, for as long as the engine lives. */
/* The most BATCH programs a driver's step costs name (--batch_step_us). */
#define SERVING_BATCH_COSTS 10u
/* The rows of a session in a step that several share (pair_users_from): its last token and a proposal behind it; and of
 * the smallest such step, two sessions'. */
#define SHARED_ROUND_LEAST_ROWS 2u
#define SERVING_PAIR_LEAST_ROWS \
	(SHARED_STEP_LEAST_USERS * SHARED_ROUND_LEAST_ROWS)
/* prefill_order's value for the fewest rows left first (struct engine_description_record). */
#define PREFILL_ORDER_SHORTEST 2u
/* Shortest first, with short prompt tails sharing a thin step's existing row budget. */
#define PREFILL_ORDER_SHORT_ROWS 3u
/* PREFILL_ORDER_SHORT_ROWS with equal prompts finished one after another (the strict serial ties of v0.0.9: a better
 * median first token, a worse worst); 2 and 3 share chunks round-robin among prompts with about as many rows left, at
 * most twice the fewest left or a wide chunk more (scheduler_flights.c prompt_order_pick). */
#define PREFILL_ORDER_SERIAL_TIES 4u
/* prefill_lead_chunks at most (struct engine_description_record) */
#define PREFILL_LEAD_MOST_CHUNKS 4u
/* prefill_mixed_chunks: mixed chunks and longer turns for a prompt beside a much longer one */
#define PREFILL_MIXED_TURNS 2u
/* Extra full programs for one cold text prompt. Joined tails split into two halves of whole spans. */
#define PREFILL_JOIN_PADDED 2u
#define PREFILL_JOIN_UPPER 3u
#define PREFILL_UPPER_SHORT_ROWS 2816u
#define PREFILL_UPPER_LONG_ROWS 4096u
#define PREFILL_JOIN_ROWS 1920u
#define PREFILL_JOIN_LAST 640u
#define PREFILL_TAPER_ROWS 320u
#define PREFILL_TAPER_LAST 192u

#define PREFILL_DECODE_MOST_ROUNDS 64u
#define PREFILL_DECODE_MOST_SHARE 100u

/* A model's numbers the engine reads (engine_create takes them as one record, the description stays as it was),
 * made by the cli from the model's descriptor (models/model_entry.h), checked and copied at create: commands,
 * checkpoints and plans read them, never a row; the server takes them once at its start (engine_model_numbers_of). */
struct engine_model_numbers {
	uint32_t kept_granule; /* a kept prefix ends on a multiple of it: a power of two (tested as a mask) */
	uint32_t kept_lag; /* and at most so many rows behind its slot's reach: 1 or more */
	uint32_t cone_layer_count; /* the prefill cone's decoder layers, at most STEP_ROW_CONE_MASK; 0: no cone */
	uint32_t cone_window_behind; /* rows before its own a cone layer's row reads: 1 or more with a cone */
	uint32_t cone_rows; /* 1 + (cone_layer_count - 1) cone_window_behind, at most STEP_WIDE_MOST_ROWS */
	/* the exact plan: fewer full rows the reference halves into 64-row chunks alone, the tail program every plan
	 * takes, the one beside the longest, and a tail program's rows at most */
	uint32_t exact_tail_from, exact_tail_rows, exact_tail_long_rows,
		exact_tail_most_rows;
};

/* The cone table create builds (one byte a row): for each behind below model->cone_rows, the cone's decoder layers
 * whose output of a prompt row behind rows before one that needs them all is read, cone_layer_count less
 * ceil(behind / cone_window_behind); numbers create admits. */
void engine_cone_layers_fill(const struct engine_model_numbers *model,
			     uint8_t *layers_out);

#define POOL_GROWTH_LEAST \
	64u /* pool_growth_tokens: two rounds' rows and more (scheduler_pool.c) */

typedef MUST_CHECK result_status (*engine_row_logits)(void *context,
						      bool on_lane,
						      uint32_t row,
						      float *logits_out);

#define SESSION_FILE_LIMIT_MS 10000u
struct engine_description_record {
	const char *model_name; /* the model's one name (model_program.h) */
	const void *
		front_end_tables; /* the pack's tokenizer and template tables, digest checked at load */
	uint64_t front_end_table_byte_count;
	uint32_t session_slot_count;
	uint32_t context_token_limit;
	uint32_t vocabulary_size;
	uint32_t end_token_id;
	uint32_t front_steps; /* 1: a prompt's rows before its cone are front steps (model_program.h); 0: none */
	uint32_t wide_rows; /* 0, or the driver's wide program's rows: front rows run in wide steps of that many */
	uint32_t chunks_in_flight; /* a prompt's chunked rows in about so many chunks at least (scheduler.c); 0: 1 */
	uint32_t prefill_margin; /* chunks_in_flight 1: full rows beyond a prompt's cone (scheduler.c); 0: the
				  * default */
	uint32_t prefill_join_tail; /* 1 joins groups, 2 pads, 3 merges the lower and upper passes */
	uint32_t prefill_taper; /* 1: shorter full steps toward the pipeline's end */
	uint32_t prefill_fast_plan; /* chunks_in_flight 1: 1 the largest chunk that fits, not the exact plan */
	/* Experimental fixed-capacity prefill; aligned fronts, inactive tail
         * rows and an eight-row cache phase. Requires uncapped reserved chunks
         * and compatible padded WIDE/FULL programs; other cold bits than plan
         * 0. */
	uint32_t prefill_prefix_stable;
	/* 1: prompts one at a time in the order their commands came (scheduler.c's prompt_head): only the oldest
	 * command still in its prompt takes chunks or prompt rows, so its first token comes after its own prompt rather
	 * than after every prompt in flight; 0: the owners' turns (each prompt a chunk in turn). Each prompt's chunks
	 * are the same. PREFILL_ORDER_SHORTEST: of the prompts the one with the fewest rows left goes first (ties: the
	 * oldest), so a short prompt does not wait behind a long one's prefill; prompts with about as many left share
	 * chunks (prompt_order_pick). PREFILL_ORDER_SHORT_ROWS also admits other no-chunk prompt tails whose remaining
	 * rows fit a thin step's row budget. Whole chunks and the decode cadence are unchanged. */
	uint32_t prefill_order;
	/* 0, or with either shortest order: after so many steps in a row of prompts other than the oldest, a step
	 * of the oldest's (no prompt waits for ever behind shorter ones); 0: the fewest rows left alone decide */
	uint32_t prefill_order_wait;
	/* 0 or 1: every prompt a wide or full chunk a turn; n up to PREFILL_LEAD_MOST_CHUNKS: of two or more prompts
	 * with chunks the one with the fewest rows left n chunks a turn (scheduler_flights.c chunk_turn_after), every
	 * other still one, so its last steps run beside the others' chunks. A prompt's bits are the same; its chunks
	 * begin elsewhere only with prefill_shared_chunks. */
	uint32_t prefill_lead_chunks;
	/* 1: of several prompts that all go on with a kept prefix by a few rows, the one with the fewest left goes
	 * first in a shared chunk, and the chunks are halves while many rows wait (scheduler_flights.c chat_owner); a
	 * prompt's bits are the same. Needs prefill_mixed_chunks, a program of half of wide_rows and a chunk a turn
	 * (prefill_lead_chunks 1). 0: the turns alone */
	uint32_t prefill_chat_turns;
	/* 1: a wide or full chunk holds the next rows of as many prompts as fill its program (whole kept granules
	 * of each, the prompt whose turn it is first), and its size follows the rows all prompts still have: at most
	 * a pipeline depth's part of them, so every card has a step (scheduler_flights.c shared_chunk_rows). No
	 * prompt keeps the exact plan's tail of 64-row chunks. For programs that give a row the same bits at any row
	 * count and beside any rows (refused with the relaxed CMP order's); 0: each prompt its own chunks, the exact
	 * plan's. On BATCH, 1 instead joins runs with the same form on the exact plan, with a shortest order
	 * and its decode cap. Front and full rows stay apart. */
	uint32_t prefill_shared_chunks;
	/* with prefill_shared_chunks, 1: a full chunk that the prompts behind their fronts do not fill takes front rows
	 * of the others too (scheduler_flights.c shared_turn_count), the short end of a front goes in full chunks
	 * where those hold more rows (shared_chunk_kind), and a prompt's last rows, two thin steps' at most, go right
	 * behind its chunk (ending_prompt): a short prompt beside a long one then waits for one chunk, not for one
	 * behind each of its small steps. The same bits. 0: a chunk's rows are all front rows or none.
	 * PREFILL_MIXED_TURNS: as 1, and beside a prompt of more than four times its rows a prompt keeps its turn for
	 * several chunks (scheduler_flights.c chunk_turn_after) */
	uint32_t prefill_mixed_chunks;
	/* 0, or with prefill_order (M12's decode cadence): while the head prompt has chunks left, after so many of its
	 * chunk steps in a row a step of the decoding owners' rows comes first (each step's programs and rows as
	 * without it: the same bits); 0: the turns alone decide (with prefill_first, the decoding owners wait for the
	 * chunks) */
	uint32_t prefill_decode_every;
	/* Exact plan only: cap whole-granule chunks, retaining the original tail. chunk_rows applies always (also for
	 * numerical qualification); decode_rows only while another owner can decode, then gives that owner a round
	 * between chunks. Zero keeps the original plan; nonzero values are whole 256-row granules. */
	uint32_t prefill_chunk_rows, prefill_decode_rows;
	/* With decode_rows: this many ordinary decode rounds between chunk turns; 0 or 1 means one. */
	uint32_t prefill_decode_rounds;
	/* With decode_rows: more of those rounds, as long as decoding takes at most so many percent of the time beside
	 * a prompt (the last chunk's and the rounds' measured times; engine_burst_rounds); 0: prefill_decode_rounds
	 * alone. Only the turns follow the clock: every step's programs and rows are one round's, the same bits. */
	uint32_t prefill_decode_share;
	/* With decode_rows: 1 keeps original chunks and one decode round while multiple prompts remain. */
	uint32_t prefill_decode_waiters;
	/* 1: a full step's prompt rows carry the cone's layer count (step_records.h STEP_ROW_CONE: the decoder
	 * layers whose output of the row a later row or the head reads) for the prompt's end less the plan's
	 * margin (scheduler.c cone_end_of: prefill_margin's), so the later layers' cores and routed experts leave the
	 * row alone; a later command keeping fewer than end - margin - 1 of the prompt's tokens then runs a cone
	 * again (decoder_from). 2: the cone of the prompt's last row (a margin of 0). Needs front_steps (the
	 * driver's cone); every row read keeps its bits. 1 and 2 mark the rows CONE_TRUNKS too (the decoder layers'
	 * wide trunk products leave them alone as well); 3: 1 without it. 0: no row skips. */
	uint32_t prefill_cone_skip;
	/* 0, or the rows of a full program that takes the exact plan's 64-row tail chunks in their forms (64 a group):
	 * the tail's 64-row chunks go in steps of so many rows (scheduler.c's exact plan), each row the same bits */
	uint32_t prefill_tail_rows;
	uint32_t cold_batch_rows; /* 0 or the larger BATCH capacity for a lone cold text prompt */
	uint32_t speculative_depth; /* 0: no speculation; else the most proposals a round verifies, below most_rows */
	uint32_t lookup_ngram_most; /* host lookup's longest suffix, including hybrid mode */
	uint32_t lookup_ngram_least; /* and its shortest, at least 1 */
	uint64_t snapshot_identity; /* given: what else a snapshot's bits follow (0: none); create mixes in its own */
	uint64_t weights_digest; /* the loaded pack's header digest, which covers every extent's (an EXL3 map's: its
				  * experts' and its native ones'); 0: not known, and no session directory opens */
	uint64_t image_math_identity; /* immutable encoder arithmetic identity, mixed only into nonempty image keys; 0:
				       * the plan has no encoder, and the server refuses images */
	uint32_t hybrid_lookup_min; /* 0: device only; else minimum suffix match; lookup must also beat the device
				       draft's gain */
	uint32_t draft_trace; /* 1: each device round's session, anchor and proposals to stderr (diagnostics); 0:
				 none */
	const struct draft_policy_record *
		draft_policy; /* NULL: defaults; copied at create, need not outlive it */
	/* BATCH drivers: a step's microseconds on each of the driver's BATCH programs, fewest rows first; nonzero: each
	 * step verifies the drafts whose rows buy the most expected tokens a microsecond (scheduler.c's step plan), 0:
	 * the draft policy's depths alone */
	uint32_t batch_step_us[SERVING_BATCH_COSTS];
	/* 1: a wide or full step of any owner that has one goes before every other step (the prompts' chunks first, so
	 * that streams decode without pauses for later prompts' chunks); 0: an owner's chunk in its turn */
	uint32_t prefill_first;
	/* Reserve runnable prompt chunks from ordinary BATCH packing without reserving the decode turns. */
	uint32_t prefill_prompt_chunks;
	/* 1: the device-draft acceptance table the draft policy and the BATCH step plan read (by sampling mode,
	 * position and confidence bin) follows this server's own outcomes: each cell's matched over reached drafts, the
	 * policy's table the prior (scheduler.c, ACCEPTANCE_PRIOR_REACHED outcomes of weight), halved past
	 * ACCEPTANCE_HALVED_REACHED, so it follows the running text; 0: the policy's table as given. Drafts only: the
	 * verified tokens are the target's */
	uint32_t draft_learned_acceptance;
	/* 1: a session's table acceptances are scaled by its own ratio of matched to expected drafts (scheduler.c,
	 * SESSION_ACCEPTANCE_*), for the draft policy's depth and the BATCH step plan (Morrow's per-request
	 * acceptance); 2: the table's log-odds plus a shift fitted to the command's last reached drafts; 3: its
	 * log-odds times a scale plus a shift, both fitted so (Platt's scaling); 4: 2, its samples with each round's
	 * first unverified draft checked against the target's next draw; 5: every draft verified (acceptance 1) while
	 * the command's reached drafts and 4's hindsight checks match at 0.82 or more, else the table;
	 * 6: position-local conditional counts, including hindsight, lift underestimated confidence bins with a
	 * four-observation prior; 7: four full-depth probes, then full depth while middle-position acceptance is high
	 * (0.90 entry, 0.82 exit), otherwise the table unchanged; full probes at the configured probe interval;
	 * 8: four full probes, then second-position acceptance (0.90 entry, 0.80 exit, two observations), vetoed by
	 * repeated middle failures; otherwise the table unchanged, with full recovery probes only while the second
	 * position stays strong; 9: the second-position rule with four observations and no full-depth warmup;
	 * 10: position residual calibration in both directions; the second-position full-depth choice applies
	 * directly at one owner while BATCH planning retains calibrated conditional probabilities; one bounded
	 * full-depth exploration per BATCH flight, only when real row capacity permits;
	 * 0: the table alone. Drafts only */
	/* 11: residual probabilities with observed successful pure-decode row/tail shape costs; one-owner RATE
	 * uses request-local whole-round depth costs after warmup, with bounded full-depth recovery probes. */
	uint32_t draft_session_acceptance;
	/* 1: a command's first device-draft round takes the policy's depth from the drafts' confidences (as every later
	 * round); 0: it is a forced probe of one draft (rounds_since_device_draft starts at the probe interval).
	 * Drafts only */
	uint32_t draft_start_economic;
	/* 1: while one session's command is live (scheduler_flights.c lone_session), the rate objective drafts at the
	 * fixed depth, the policy a one-session serve takes (the cli sets it only where several sessions chose the
	 * rate objective: --draft_lone_fixed, no --draft_policy, no BATCH); 0: the rate objective whatever the live
	 * sessions. Each step's make-up reads it, so a command that arrives takes the next step; drafts only */
	uint32_t draft_lone_fixed;
	/* The positions of the draft block behind a round of a command that samples (its temperature above 0), where
	 * fewer than the programs'; 0: the programs' for every command. At T>0 fewer drafts are accepted, and the
	 * last ones cost the sampling card more than they bring. No BATCH; drafts only */
	uint32_t draft_sampled_block;
	/* A lone live session's round in up to so many steps that follow each other down the pipeline (draft_policy.h
	 * draft_round_cut; DRAFT_ROUND_STEPS at most); with two sessions or more one step each (two decoders' cut
	 * rounds lost 3 % on PP5: 224.7 -> 218.0 tok/s, 20 Dec 2026). A refused draft ends the round with the step
	 * that holds it, and the steps behind that one are void. 0 and 1: one step. With a pipeline and the rate
	 * objective, or the cost objective, which then holds for several sessions alone: a lone session's rounds are
	 * cut by the rate objective's table (draft_policy_lone), draft_session_acceptance aside; drafts only */
	uint32_t draft_round_steps;
	uint32_t draft_lone_rounds; /* opt in to the cost objective extension */
	/* From so many sessions past their prompts on, and with more of them ready than steps may still take off, a
	 * step of the pipeline takes several of them, each with its proposals and a draft behind them: the first in
	 * turn and the next ones, at most as many as a program drafts for (step_drafting_users), and one is left for
	 * every other step that may take off. The card with the head then drafts for each of them, and every other card
	 * runs one step for all. The last step that may take off cuts rounds too long to share it. Not while a session
	 * reads a prompt; each row has the bits of a step of its own. With steps of two rows a session, so
	 * at least SERVING_PAIR_LEAST_ROWS; 0: one session a step */
	uint32_t pair_users_from;
	/* The same for the decode lane's steps beside a prompt, by its own steps in flight: more tokens for the
	 * sessions that draw, a later first token for the prompt. With a lane whose driver has that program; 0: one
	 * session a step */
	uint32_t lane_pair_users_from;
	/* The lane's steps in flight at most while so many sessions draw, so that a prompt keeps its share of the
	 * cards; no effect without lane_pair_users_from. 0: as many as with fewer */
	uint32_t lane_pair_steps;
	/* From so many sessions that draw on, one step more than those. 0: never */
	uint32_t lane_more_steps_from;
	struct shared_step_prices
		pair_prices; /* a third and a fourth session's */
	/* 1: the BATCH step plan cuts its list of drafts (most probable first) only between drafts of unequal reach,
	 * so drafts of equal reach (identical commands' at the same place) are verified all or none and identical
	 * commands keep identical depths; 0: anywhere (the earlier owner's draft first). Drafts only */
	uint32_t batch_plan_ties;
	/* Immutable producer assertion: this actual placement, arithmetic and prefill recipe support exact cold-plan
	 * boundaries. Zero means unknown/unqualified and cannot authorize cross-session slot copies. This capability
	 * is not a user knob and does not select a prefix policy, numerical form or scheduling behavior. */
	uint32_t prefix_cold_plan_qualified;
	/* The same kind of assertion: a thin or BATCH step's row has the same bits beside any others (0: unknown, and
	 * engine_thin_prefix gives none). */
	uint32_t prefix_thin_qualified;
	/* 1: emit end-token draws and continue to the token/context limit. Non-speculative THIN only. */
	uint32_t ignore_eos;
	/* With the elastic session pool: a command reserves its prompt and so many tokens, and its reserve moves on by
	 * as many while it decodes (scheduler_pool.c); where the pool then has no room, the youngest running session
	 * is paused, its pages in the host's memory, and goes on once there is: the same tokens. 0: a command reserves
	 * its prompt and its limit. engine_create refuses 1 to POOL_GROWTH_LEAST - 1 */
	uint32_t pool_growth_tokens;
	/* A session's file (struct session_command) or a paused session's pages without a byte moved for so many
	 * milliseconds: that command fails, its disk does not answer. 0: SESSION_FILE_LIMIT_MS */
	uint32_t session_file_limit_ms;
	/* The logits of a row of the step that landed last on the cards' queue or, on_lane, on the decode lane's, with
	 * no step in flight on that queue: vocabulary_size of them into logits_out, on the stepping thread (a
	 * constrained command's, struct answer_constraint). NULL: none, and such a command is refused with
	 * STATUS_UNSUPPORTED */
	engine_row_logits row_logits;
	void *row_logits_context;
	/* row_logits alone: they are there only for a step with a row of STEP_ROW_WHOLE: the prompt's last of a
	 * constrained command and, behind its first token that does not fit, whose row runs again, every one of it */
	bool row_logits_on_flag;
};

struct inference_engine;
struct step_driver;

/* The program's side. The driver's programs read up to most_rows rows a step (1 to LINEAR_MAXIMUM_ROWS), its
 * host experts attached; the description's pointers outlive the engine, which copies the record. The driver is the
 * engine's until destroy returns. A NULL argument, a slot count of 0, a context limit or vocabulary of 0, an end
 * token outside the vocabulary, model numbers (copied) outside their bounds (struct engine_model_numbers),
 * front_steps other than 0 or 1 or set where the driver's programs carry no cone
 * (step_cone_rows), wide_rows other than 0 or the rows of the driver's wide program
 * (step_wide_rows, which needs front steps), and speculative_depth not below most_rows or above a thin step's
 * rows less one, or above the driver's nonzero draft block size; that block must fit the five calibration positions.
 * A device draft with several slots needs a pipeline.
 * Host lookup (including hybrid) needs 1 <= least <= most <= 16. Hybrid needs a device draft, speculation enabled,
 * and hybrid_lookup_min <= lookup_ngram_most. A non-NULL draft_policy must pass draft_policy_valid. These are
 * STATUS_INVALID_ARGUMENT; memory, the descriptor or the thread refused
 * STATUS_OUT_OF_MEMORY (fault point engine_resources). destroy ends the command that runs at its next step
 * boundary, with no final event, and joins the thread; it accepts NULL. */
MUST_CHECK result_status
engine_create(struct step_driver *driver,
	      const struct engine_description_record *description,
	      const struct engine_model_numbers *model, uint32_t most_rows,
	      struct inference_engine **engine_out);
void engine_destroy(struct inference_engine *engine);

/* Release usage data. Last completed generation command in this slot, and engine lifetime completed-command totals.
 * Read after its final event, before submitting another command. Either output may be NULL, but not both; outputs
 * must be distinct. NULL engine, bad slot or aliased outputs: INVALID_ARGUMENT; active slot: BUSY. On failure outputs
 * stay untouched. Session save/load commands do not change these statistics. Fixed storage, no card work. */
MUST_CHECK result_status
engine_draft_statistics(struct inference_engine *engine, uint32_t session_slot,
			struct draft_statistics *command_out,
			struct draft_statistics *total_out);

/* The model numbers create copied (the server's kept granule and lag); NULL for a NULL engine. */
const struct engine_model_numbers *
engine_model_numbers_of(const struct inference_engine *engine);

/* First user: the server at start (its tokenizer, the model list, the refusal of a prompt that is too long). */
MUST_CHECK result_status
engine_describe(const struct inference_engine *engine,
		struct engine_description_record *description_out);
/* Last resumable cold-plan boundary <= maximum, for a generating text prompt. The caller proves the retained
 * rows have this same cold-plan provenance and invariant THIN arithmetic. Uses immutable prepared sizes only;
 * checks front seams and declines cone rewinds. Fixed exact plan only; multiple slots require chunk reservation
 * by prefill_first or prefill_order, and both prefill row caps must be zero. Other plans return boundary 0.
 * With prefix-stable
 * prefill this rounds to its owner phase and leaves a whole cone when starting
 * below decoder_from. The caller additionally clips to the growing donor's original
 * headless prompt prefix; generated THIN rows are excluded.
 * No card work.
 * Invalid pointers, empty/out-of-context prompt, maximum >= prompt_tokens or decoder_from beyond context:
 * INVALID_ARGUMENT, output untouched. Same-length provenance is not inferred from matching tokens here. */
MUST_CHECK result_status engine_prefix_boundary(
	const struct inference_engine *engine, uint32_t prompt_tokens,
	uint32_t maximum, uint32_t decoder_from, uint32_t *boundary_out);
/* The most first tokens, at most maximum, that a generating text prompt of prompt_tokens may keep and still draw its
 * first token from its cold read's bits, for a prompt whose cold read runs in a thin step's forms alone: THIN and
 * BATCH steps, and the thin-tail programs (fewer rows than STEP_WIDE_LEAST_ROWS). In such a form a row's layers and
 * cache entries follow its token, its place and the rows before it alone, not the step's other rows
 * (prefix_thin_qualified), so tokens a slot read in these forms too (session_state's thin_count) hold the cold read's
 * bits. The target head alone has another form for a step of one row, so the last row of a prompt runs alone in both
 * reads or in neither; the answer's later tokens take the form their drafts give them. 0: none (a recipe not
 * qualified, a prompt that begins with a chunk or with front rows, prefix-stable prefill, or maximum >=
 * prompt_tokens). Reads immutable prepared sizes only; no card work. */
uint32_t engine_thin_prefix(const struct inference_engine *engine,
			    uint32_t prompt_tokens, uint32_t maximum);
/* The most first tokens, at most maximum, that two cold text prompts of these lengths run in the same steps: wide steps
 * of front rows alone, the same chunks at the same positions, ending at a chunk's end and a whole cone and its margin
 * before the shorter prompt's end. A prompt that goes on from there runs the steps of its whole cold run. 0: none (no
 * front steps, or prefix-stable prefill). Reads immutable prepared sizes only; no card work. */
/* The term a serve's prompt chunks of their own (prefill_prompt_chunks) fold into its session snapshots' identity
 * (engine_create); 0 at 0. No card work. */
uint64_t engine_prompt_chunks_identity(uint32_t prefill_prompt_chunks);
uint32_t engine_shared_front(const struct inference_engine *engine,
			     uint32_t prompt_tokens, uint32_t other_tokens,
			     uint32_t maximum);
MUST_CHECK result_status
engine_submit(struct inference_engine *engine,
	      const struct generation_command_record *command);
/* The tokens a command reserves when it is admitted, to ask engine_session_room for: its prompt and its limit, within
 * the context; under a growing reserve (pool_growth_tokens) its prompt and one growth step, unless the whole of it
 * would not fit the pool even alone (then the whole: ENGINE_ROOM_NEVER). A prompt past the context: UINT32_MAX. */
uint32_t engine_command_room(struct inference_engine *engine,
			     uint32_t prompt_tokens, uint32_t limit);
/* Under a growing reserve: whether a running command needs room that idle slots hold, which slot and how many tokens.
 * The front end then makes it, before it admits another: engine_session_room of them answers ENGINE_ROOM_RECLAIM until
 * enough idle slots are dropped (engine_session_drop). It asks again on each of its turns. */
bool engine_pool_wanted(struct inference_engine *engine,
			uint32_t *session_slot_out, uint32_t *token_count_out);
/* With the elastic session pool (--session_pool=elastic): whether a command of session_slot reaching token_count
 * tokens (its prompt and its limit) fits each card beside every other slot's reserve (ENGINE_ROOM_FITS; always without
 * the pool), once the idle slots' reserves are taken back (ENGINE_ROOM_RECLAIM: engine_session_drop), once the busy
 * slots end too (ENGINE_ROOM_WAIT) or never (ENGINE_ROOM_NEVER). engine_submit refuses one that does not fit with
 * STATUS_BUSY_VALUE. Under a growing reserve, what fits an idle slot is its reserve from this call on (its command
 * comes next; a drop gives it back), and a new command waits (ENGINE_ROOM_WAIT) while a running one waits for room. */
enum engine_room {
	ENGINE_ROOM_FITS,
	ENGINE_ROOM_RECLAIM,
	ENGINE_ROOM_WAIT,
	ENGINE_ROOM_NEVER
};
enum engine_room engine_session_room(struct inference_engine *engine,
				     uint32_t session_slot,
				     uint32_t token_count);
/* Whether session_slot's own reserve already covers a command reaching token_count tokens, on every card (always
 * without the elastic pool): admitting it takes no granule the other slots could need. */
bool engine_session_covered(struct inference_engine *engine,
			    uint32_t session_slot, uint32_t token_count);
/* Takes back an idle slot's elastic pool reserve (STATUS_BUSY_VALUE for a slot with a command or a read lease): the
 * slot holds no tokens after it, its holds dropped before the next command's first step; a later command keeps none
 * of it. */
MUST_CHECK result_status engine_session_drop(struct inference_engine *engine,
					     uint32_t session_slot);
/* A forced continuation (teacher forcing, anemone capture): the command's generated tokens are token_ids, committed
 * in place of the draws, which the TOKEN events carry (an event's logit is the draw's where the draw is the token,
 * else 0). Only the limit ends it: the end token never does. With rows above 1, a row that draws behind a generated
 * token goes in one step with the next forced tokens as its proposals, at most rows - 1 of them (none behind the
 * prompt's last row), every one accepted. No drafter proposes, no draft runs (no DRAFTS row) and no draft statistic
 * counts. After every landed step that drew rows of it, rows_landed gets them on the stepping thread, with no step in
 * flight, before any later step and before the command's final event: the step's rows and results, its row count,
 * the first drawing row of the command and how many drew; the driver's cards still hold that step's arrays. Its
 * failure fails the command with its status. The record, the tokens and the context are borrowed until the final
 * event is taken. submit refuses (STATUS_INVALID_ARGUMENT, nothing queued) what engine_submit refuses, an engine of
 * more than one session slot or a BATCH one, a kept count other than 0, a temperature other than 0, a top_p other than
 * 1, a top_k, a reasoning budget, images, a limit other than token_count, no tokens or callback, a token outside the
 * vocabulary, rows of 0 or above speculative_depth + 1, and new tokens and token_count - 1 beyond the context; a
 * command still live on the single slot (forced or not) is STATUS_BUSY_VALUE, as for engine_submit. */
struct step_row_record;
struct step_row_result;
struct engine_forced_continuation {
	const uint32_t *token_ids;
	uint32_t token_count;
	uint32_t rows; /* drawing rows a step at most: 1, or 2 to speculative_depth + 1 */
	MUST_CHECK result_status (*rows_landed)(
		void *context, const struct step_row_record *rows,
		const struct step_row_result *results, uint32_t step_row_count,
		uint32_t first_row, uint32_t row_count);
	void *context;
};
MUST_CHECK result_status
engine_submit_forced(struct inference_engine *engine,
		     const struct generation_command_record *command,
		     const struct engine_forced_continuation *forced);
/* A session command: refused as submit refuses (a busy slot, a full queue, a tag in use), and for an operation or
 * descriptor that is none, a save of more tokens than the session ran or of none, or with a reach, a load beyond the
 * context or off the kept granule (serving_cursor.h) or whose reach is below its count or beyond the context, and a
 * reserved field that is not zero. */
MUST_CHECK result_status engine_session(struct inference_engine *engine,
					const struct session_command *command);
/* The elastic pool's room of a load whose file the front end still opens: token_count tokens are the idle slot's
 * reserve from this call on, as engine_session makes them, so that no other command is admitted into that room
 * meanwhile. Gives the reserve before it, for engine_session_unreserved where no engine_session follows. */
uint32_t engine_session_reserved(struct inference_engine *engine,
				 uint32_t session_slot, uint32_t token_count);
void engine_session_unreserved(struct inference_engine *engine,
			       uint32_t session_slot, uint32_t reserve);
/* What the sessions' files move through, made before the first command and not at the first file's, where the other
 * sessions' tokens would wait for it. Behind a command: STATUS_BUSY_VALUE. */
MUST_CHECK result_status
engine_session_files_ready(struct inference_engine *engine);
/* Reserves both current idle generations. Only destination receives a final event; source remains unchanged and
 * cannot accept writers until every copy drains. Success holds exactly token_count with the source's actual reach;
 * cancellation/non-device failure discards destination history for a cold restart. Hardware failure poisons the engine.
 * Stale generations/invalid boundaries return INVALID_ARGUMENT; busy slots/read leases return BUSY with no change. */
MUST_CHECK result_status
engine_session_clone(struct inference_engine *engine,
		     const struct session_clone_command *command);
/* Reads idle-slot metadata; refuses NULL, an absent slot (INVALID_ARGUMENT) or a live command (BUSY).
 * Leaves the output untouched on failure. No card work. */
MUST_CHECK result_status engine_session_state(struct inference_engine *engine,
					      uint32_t session_slot,
					      struct session_state *state_out);
/* Ends the command of a slot at the next step or speculative-round boundary, with one CANCELLED as its final
 * event. A slot with no command, or whose final event is already queued, is left alone. Fails only for a NULL
 * engine or a slot the engine does not have. First users: a matched stop sequence, and a client that went away. */
MUST_CHECK result_status engine_cancel(struct inference_engine *engine,
				       uint32_t session_slot);
/* The engine's failure, after which it takes no command and runs no step; STATUS_OK while it serves, also behind a
 * command that failed alone (its FAILED event's status), and for NULL. It is set before that command's final event. */
MUST_CHECK result_status engine_failure(struct inference_engine *engine);
/* function(context) on the stepping thread at its next idle point: no command running, no step in flight, the cards
 * the engine's alone; commands submitted meanwhile wait until it returns (none is taken while it is asked). Blocks
 * until it ran, and returns its status; STATUS_TIMED_OUT, withdrawn, if no idle point came within
 * wait_limit_nanoseconds (once begun it is waited for: its own waits bound it); STATUS_BUSY_VALUE while another call
 * is asked or the engine ends; the engine's failure once it failed. One caller at a time; never beside
 * engine_destroy. First user: serve's mid-serve dump of diagnostic sums (DIAG_MOE_STATS, SIGUSR1). */
typedef MUST_CHECK result_status (*engine_idle_function)(void *context);
MUST_CHECK result_status engine_idle_call(struct inference_engine *engine,
					  engine_idle_function function,
					  void *context,
					  uint64_t wait_limit_nanoseconds);
/* Takes the next event if one is waiting; event_available_out says whether it did. */
MUST_CHECK result_status engine_next_event(struct inference_engine *engine,
					   struct generation_event *event_out,
					   bool *event_available_out);
/* A descriptor that polls readable while events are waiting, for the poll loop of a server. The front end only
 * polls it: it never reads, writes or closes it, and it lives as long as the engine. This is a semaphore eventfd:
 * the engine writes one count per queued event and engine_next_event reads one per taken event. */
MUST_CHECK result_status
engine_event_descriptor(struct inference_engine *engine, int *descriptor_out);

#endif
