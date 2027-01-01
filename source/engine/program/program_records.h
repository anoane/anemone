/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * program_records.h: the records of an execution program, with their sizes: where every unit sits, the limits a
 * program is planned for, hand-offs, segments, views, expert pauses, session ranges, window checkpoints, the cards'
 * records, leases and the program itself; and the vocabulary a program's sampling takes.
 */
#ifndef PROGRAM_RECORDS_H
#define PROGRAM_RECORDS_H

#include <stdbool.h>
#include <stdint.h>

#include "numerics.h"
#include "step_records.h"
#include "engine/backend/backend_seam.h"

#define PROGRAM_NOWHERE \
	UINT64_MAX /* in place of an offset: the card holds no such area */
#define SEGMENT_NO_LAYER UINT32_MAX /* the layer of a segment that runs none */
#define SEGMENT_PAUSE_PAIR_OUTPUTS \
	1u /* a segment ends before a row sum of pairs computed elsewhere */
#define SEGMENT_PAUSE_EXPERT_UPLOADS \
	2u /* a segment ends behind a router: an expert pause follows */
#define EXPERT_PAUSE_MATRICES \
	3u /* gate, up, down: the offsets of a job (linear_records.h) */
#define EXPERT_PAUSE_BYTES 80
#define HAND_OFF_BYTES 48
#define SEGMENT_BYTES 24
#define STEP_VIEW_BYTES 16
#define SESSION_RANGE_BYTES 40
#define WINDOW_CHECKPOINT_BYTES 40
#define VISIT_LEASE_BYTES 12

/* Where every unit sits. The caller numbers the cards. */
struct placement_record {
	const uint32_t *
		card_of_unit; /* per unit: a card, or PLACEMENT_IN_HOST_MEMORY */
	uint32_t unit_count; /* the pack's */
	uint32_t card_count; /* every card of card_of_unit is below it */
};

/* What the state is sized for and how products add, chosen at load. A row capacity is 1 to
 * STEP_WIDE_MOST_ROWS (the model's geometry). A valid value that no kernel of this build takes yet (8-bit state; a
 * context past the model's context without candidates) is UNSUPPORTED. A thin step carries at most
 * LINEAR_MAXIMUM_ROWS rows whatever the capacity: a capacity above it is a wide step's chunk. A model with a
 * draft head (the units after its head) plans it only with draft_positions set: its tensors and state then join the
 * plan, on a placement that can run them (else UNSUPPORTED); with 0 the plan is that of a model without one. */
enum state_width_code { STATE_WIDTH_8 = 8, STATE_WIDTH_16 = 16 };
#define PROGRAM_LIMIT_WORDS \
	4u /* a model's own limit words: what only its plan and programs read */
#define PROGRAM_LIMIT_NAMED_WORDS \
	3u /* the first of them, which generic users still spell by name (program_limits' official fields) */
/* The most session slots a server takes: a bound on slot index arithmetic and allocation sizes, not a serving cap
 * (the fit or --session_slots gives the count). */
#define SERVING_SLOTS_MOST 1024u
struct program_limits {
	uint32_t context_token_limit; /* tokens one session may hold: at most the model's */
	uint32_t row_capacity; /* the most rows one step carries */
	uint32_t session_capacity; /* session slots */
	enum state_width_code state_width; /* bits of a stored attention value */
	enum linear_profile_code linear_profile;
	enum linear_order_code linear_order;
	enum cmp_order_code
		cmp_order; /* class 80 trunk and routed experts; reference by default */
	uint32_t draft_positions; /* 0: no draft; else 5..7 positions of the draft block */
	union { /* a model's words (its accessors), which generic users still spell by these fields */
		uint32_t model_words[PROGRAM_LIMIT_WORDS];
		struct {
			uint32_t official_hc_rows; /* 0: existing HC; 1/3/4/8: pinned reference HC shape;
						    * experimental original-weight thin PP only */
			uint32_t official_reference; /* 0: retained programs; 1: original serial M1
						      * reference arithmetic. */
			uint32_t image_rows; /* the rows of its images a session's window holds; 0: the model's own
					      * (all of them on a layer split, model_encoder.h's least on a TP split) */
			/* the rest, through the model's accessors only: the named words span model_words whole, so
			 * the union holds no padding and the limits compare as bytes */
			uint32_t other_model_words[PROGRAM_LIMIT_WORDS -
						   PROGRAM_LIMIT_NAMED_WORDS];
		};
	};
};
/* A model's fold of its own limit words into a session snapshot's identity (step_session_identity): each word that
 * changes the state as hash = (hash ^ value) * PROGRAM_IDENTITY_PRIME (FNV-1a, 64 bits); NULL: the model has none. */
#define PROGRAM_IDENTITY_PRIME 0x100000001B3ull
typedef uint64_t (*program_limits_identity)(const struct program_limits *limits,
					    uint64_t hash);

/* A model's numbers the step driver reads (step_driver_create): the kept granule, a power of two (the driver tests
 * it as a mask), on a multiple of which a session checkpoint and a session copy end; the token an image row
 * carries; the fold of its limit words into a session snapshot's identity. The model's entry gives them
 * (models/model_entry.h, model_step_numbers). */
struct step_model_numbers {
	uint32_t kept_granule;
	uint32_t image_token_id;
	program_limits_identity limits_identity; /* NULL: no words */
};

/* The short fitted widths keep all upper rows, so their live interval
 * may extend down to the previous width plus one. Suffix-only programs
 * must keep the original granule bound. */
#define PROGRAM_QUARTER_ROWS (STEP_WIDE_MOST_ROWS / 4u)
#define PROGRAM_THREE_QUARTER_ROWS (STEP_WIDE_MOST_ROWS - PROGRAM_QUARTER_ROWS)
#define PROGRAM_EIGHTH_ROWS (PROGRAM_QUARTER_ROWS / 2u)
static inline uint32_t program_full_padding(uint32_t rows, bool fitted)
{
	if (fitted && rows == PROGRAM_QUARTER_ROWS)
		return PROGRAM_EIGHTH_ROWS - 1u;
	if (fitted &&
	    (rows == STEP_HALF_MOST_ROWS || rows == PROGRAM_THREE_QUARTER_ROWS))
		return PROGRAM_QUARTER_ROWS - 1u;
	return (rows == PROGRAM_THREE_QUARTER_ROWS ? PROGRAM_EIGHTH_ROWS :
						     STEP_FULL_GRANULE_ROWS) -
	       1u;
}

/* prefill_cone_skip's value for the cone of a prompt's last row alone (a margin of 0) */
#define PROGRAM_CONE_SKIP_TIGHT 2u

/* prefill_dead_halves: with the exact plan and the cone (chunks_in_flight 1, no fast plan, prefill_cone_skip), the
 * least rows between the last row of a full chunk of whole STEP_FULL_GRANULE_ROWS-row granules (no tail
 * program's) and its prompt's cone end's last row (the scheduler's cone_end_of); 0: no such bound (another plan, no
 * cone). cone_margin: the model's kept lag less 1 (the scheduler's cone margin). A program built for the bound may
 * leave a decoder layer's sums of a half none of whose rows' outputs there the cone reads (the model's cone layers
 * of the half's last row's least distance). */
static inline uint32_t
program_full_cone_behind(uint32_t cone_margin, uint32_t front_steps,
			 uint32_t chunks_in_flight, uint32_t prefill_fast_plan,
			 uint32_t prefill_margin, uint32_t prefill_cone_skip)
{
	const uint32_t kept = prefill_cone_skip == PROGRAM_CONE_SKIP_TIGHT ?
				      0u :
			      chunks_in_flight == 1u && prefill_margin != 0 &&
					      prefill_margin < cone_margin ?
				      prefill_margin :
				      cone_margin;
	return front_steps == 0 || prefill_cone_skip == 0 ||
			       chunks_in_flight != 1u ||
			       prefill_fast_plan != 0 ||
			       kept >= STEP_FULL_GRANULE_ROWS ?
		       0u :
		       STEP_FULL_GRANULE_ROWS - kept;
}

/* After its segment, byte_count bytes of each row of the step (with a view, of the from card's view's rows) from one
 * card's arena to another's, row r at offset + r byte_count; with an entry_ratio q, of the rows at a position p with
 * (p + 1) % q = 0 only, entry p / q of the row's session at offset + session slot * session_stride + (p / q)
 * byte_count (a pool entry or key a card mirrors). */
struct hand_off_record {
	uint64_t source_offset;
	uint64_t destination_offset;
	uint64_t session_stride; /* 0 where entry_ratio is 0 */
	uint32_t byte_count;
	uint32_t entry_ratio;
	uint32_t from_card;
	uint32_t to_card;
	uint32_t after_segment;
	uint32_t view; /* 0: the step's rows */
};

/* What a program runs (wide_prefill.md 2, 3):
 *   THIN  steps of 1 to row_count rows, at most LINEAR_MAXIMUM_ROWS: every unit over every row (a token of
 *         each session, a short prompt's rows).
 *   WIDE  a chunk: steps of STEP_WIDE_LEAST_ROWS to row_count rows of one session, consecutive positions:
 *         the units every row of a prompt needs, which the model names (the first model: its layers below 20 and
 *         layer 20's front, its geometry); its slabs read views.
 *   CONE  steps of exactly row_count rows, a prompt's last, behind its chunks: the other units, each over the rows a
 *         later unit or the head reads (the model's cone), through views; then the head on the flagged rows.
 *   FULL  steps as WIDE's: every unit over every row, slabs through views, then the head on the flagged rows. It
 *         serves a prompt or continuation of fewer rows than the cone program's (views lie at fixed rows, so no cone
 *         is cut shorter) and every prompt with the cone off (wide_prefill.md 8, B4).
 * In profile 1 a prompt's chunks and cone, or its full steps, leave the bytes its thin steps leave in all state a later
 * step reads (pools, key tiles, the window rows of the last 128 positions) and in the flagged rows' logits (B3).
 * A thin program may also carry front steps: steps whose rows all have STEP_ROW_FRONT (step_records.h). Such a
 * step runs the segments before front_segment_count and the hand-offs behind them, and no head: the units every row of
 * a prompt needs (WIDE's), whose state every later row reads. A prompt's last cone_rows rows need every unit; a row
 * before them may be a front row, since nothing the other units compute for it is read again (the first model: the
 * decoder's layers, its cone). A full step may hold such rows too behind its first, which is none: every unit runs,
 * what the others compute for them is not read. The front ends on a run of the step driver: no run crosses it. */
/*   BATCH (tp4_v3_b, staged with tp4_v3's host half; TP plans that ask for it): steps of 9 to row_count rows
 *         (at most 64) of several sessions: every unit over every row through slab views, then on the cards that
 *         sample, slab by slab, the head and the sampler over the slab's flagged rows; the result area is one per
 *         slab: slab s's at the card's result_offset plus s (STEP_RESULT_BYTES + 8 STEP_ROW_RESULT_BYTES),
 *         each the slab view's sequence and row count. */
enum program_kind {
	PROGRAM_THIN = 0,
	PROGRAM_WIDE = 1,
	PROGRAM_CONE = 2,
	PROGRAM_FULL = 3,
	PROGRAM_BATCH = 4,
	PROGRAM_KIND_COUNT = 5 /* number of kinds; not a kind */
};
/* Shared with the step driver's BATCH (step_records.h; tp4_v3's host half): 64 rows, 80-byte slab result areas. */
#define PROGRAM_BATCH_MOST_ROWS STEP_BATCH_MAXIMUM_ROWS
#define PROGRAM_BATCH_SLAB_RESULT_BYTES STEP_BATCH_SLAB_RESULT_BYTES

/* A view of a step: a step block and rows of its own (step_records.h) at block_offset of a card's arena, which the
 * step driver writes with the step area: the step's rows from first_row on, at most row_limit (1 or more) of them,
 * their count (0 where the step has none from first_row on) and the step's sequence. Row r of a view is row
 * first_row + r of the step, so a launch that reads it finds its per-row arrays first_row rows into the step's: a
 * slab of a wide step, a layer of the cone. View 0 is the step area itself, views 1 .. view_count a card's views[]. */
struct step_view {
	uint64_t block_offset;
	uint32_t first_row;
	uint32_t row_limit;
};

/* Launches of one card run as one launch_run; the segments of a stage may run at once, each on its card. A layer is
 * a segment of its own, or two where an expert pause divides it. A visit of a card that holds a layer begins with its
 * step segment (layer SEGMENT_NO_LAYER), what the visit's layers read of a step (a rotation step), run at each
 * step before any other segment of that visit. */
struct segment_record {
	uint32_t card;
	uint32_t stage;
	uint32_t layer; /* or SEGMENT_NO_LAYER */
	uint32_t first_launch;
	uint32_t launch_count;
	uint32_t pause; /* 0, or SEGMENT_PAUSE_* */
};

#define EXPERT_TAG_BYTES \
	64u /* below them an expert table's entry names a form (expert_scale_form.h) */
/* Behind segment after_segment of card, which ends with SEGMENT_PAUSE_EXPERT_UPLOADS, the router of a layer
 * that keeps host_expert_count of its routed experts in host memory has written its job table (linear_records.h) at
 * jobs_offset, jobs_per_row jobs a row. A job names the layer's host expert i by three offsets equal to slots_offset
 * + i EXPERT_TAG_BYTES (a tag); its bytes are expert_byte_count from host_expert_offsets[
 * first_host_expert + i] of the host arena (loader.h), its gate, up and down matrices at matrix_offsets in them.
 * Before the next segment the step driver puts each expert a job names so into one of the card's slot_count slots
 * (slot k at slots_offset + k slot_byte_count: the same slots in every pause of the card), uploading it unless the
 * slot holds it already, and points the job's offsets there. Any other job keeps its offsets, all below
 * slots_offset. */
struct expert_pause {
	uint64_t jobs_offset;
	uint64_t slots_offset;
	uint64_t slot_byte_count;
	uint64_t expert_byte_count; /* at most slot_byte_count */
	uint64_t matrix_offsets[EXPERT_PAUSE_MATRICES];
	uint32_t first_host_expert;
	uint32_t host_expert_count;
	uint32_t jobs_per_row;
	uint32_t slot_count; /* at least jobs_per_row times the row count of the program */
	uint32_t card;
	uint32_t after_segment;
};

/* What one session keeps on a card between its steps, which a snapshot of its first n tokens takes (step.h): from
 * offset + slot * session_stride, min(unit_count, ceil(n / unit_tokens)) units of unit_bytes, or all unit_count with
 * unit_tokens 0. identity names it across the plans of one model: a snapshot's range goes back into every range of
 * that identity (a card that mirrors an owner's entries takes the same bytes). */
struct session_range {
	uint64_t offset;
	uint64_t session_stride;
	uint64_t unit_count;
	uint32_t unit_bytes;
	uint32_t unit_tokens;
	uint32_t card;
	uint32_t identity;
};

/* The elastic session pool (step.h): a range grows with its session, held for its live tokens alone, when it has
 * tokens per unit and a slot of it passes PROGRAM_POOL_LEAST_GROWING_BYTES; every other byte is held at open. */
#define PROGRAM_POOL_LEAST_GROWING_BYTES (32ull << 20u)
static inline bool session_range_grows(const struct session_range *range)
{
	return range->unit_tokens != 0 &&
	       range->session_stride >= PROGRAM_POOL_LEAST_GROWING_BYTES;
}

/* The granules of granule_bytes a slot of a growing range holds for token_count tokens (their units, at most the
 * range's), one more where its first and last granule may each be a neighbour's: the pool's need (step_pool.c) and
 * the elastic fit's floor (a model's tensor plan) both count by it, so the two never drift apart. */
static inline uint64_t session_range_granules(const struct session_range *range,
					      uint32_t token_count,
					      uint64_t granule_bytes)
{
	const uint64_t wanted =
		range->unit_tokens == 0 ?
			range->unit_count :
			((uint64_t)token_count + range->unit_tokens - 1u) /
				range->unit_tokens;
	const uint64_t bytes =
		(wanted < range->unit_count ? wanted : range->unit_count) *
		range->unit_bytes;
	return bytes == 0 ? 0 :
			    (bytes + granule_bytes - 1u) / granule_bytes + 1u;
}

/* A prompt-end checkpoint's window rows on one card. The ring has ring_rows rows of row_bytes per session,
 * each session at ring_offset + slot * ring_session_stride;
 * checkpoint_offset holds window_rows preceding a kept boundary, packed in position order, per session. Neither
 * range overlaps the other; both are inside the card's arena. These transient bytes are absent from snapshots.
 * A boundary is a multiple of the model's kept granule (step_model_numbers): every compressor group is closed, and
 * entries and keys below it remain immutable, so only window rows need copying. */
struct window_checkpoint {
	uint64_t ring_offset;
	uint64_t checkpoint_offset;
	uint64_t ring_session_stride;
	uint32_t ring_rows;
	uint32_t row_bytes;
	uint32_t window_rows;
	uint32_t card;
};

/* What one card runs, and where it keeps what the step driver and the teacher-forced harness move. The n-gram rows
 * of table t for row r lie at engram_rows_offset + (k row capacity + r) rows per token times a row's bytes, k
 * the number of the card's tables below t. */
struct program_card_record {
	const struct kernel_launch
		*launches; /* launch_count, in the order they run */
	uint64_t arena_byte_count; /* the card's arena, as arena_byte_count gives it */
	uint64_t step_offset; /* the step area (step_records.h) */
	uint64_t session_offset; /* the session settings, or PROGRAM_NOWHERE */
	uint64_t result_offset; /* the result area, or PROGRAM_NOWHERE */
	/* the head's logits (the model's geometry), or NOWHERE; of a BATCH program only an area that keeps every row of
	 * the step, in order, until the next one: a head that writes over its last rows names NOWHERE */
	uint64_t logits_offset;
	uint64_t streams_offset; /* streams its layers update in place (the model's geometry) */
	uint64_t carried_pre_offset; /* the pre a site carries on; both NOWHERE without layers */
	uint64_t engram_rows_offset; /* or PROGRAM_NOWHERE */
	uint32_t engram_tables; /* bit t: the card reads table t's rows (engram.h) */
	uint32_t launch_count;
	const struct step_view
		*views; /* view_count, in their order; none in a thin program */
	uint32_t view_count;
	uint32_t engram_row_code; /* what its launches read the table rows as: engram_description.row_code */
	uint64_t round_offset; /* the draft round record, or PROGRAM_NOWHERE */
};

/* Rows of card that its visit holding first_segment writes or takes in by a hand-off and its later visit holding
 * last_segment reads last: no later step's visit holding first_segment may run before this step's visit holding
 * last_segment has run (step.h). */
struct visit_lease {
	uint32_t card;
	uint32_t first_segment;
	uint32_t last_segment; /* of a later visit of card */
};

struct program_cone {
	uint32_t end_row; /* inclusive, relative to the first row of the step */
	uint32_t window_behind;
	uint32_t layers; /* zero for an ordinary program */
};

/* Earliest output the cone can read at a decoder layer, numbered from zero. */
static inline uint32_t program_cone_first(struct program_cone cone,
					  uint32_t layer)
{
	const uint64_t reach =
		(uint64_t)(cone.layers - 1u - layer) * cone.window_behind;
	return cone.end_row > reach ? cone.end_row - (uint32_t)reach : 0u;
}

struct execution_program {
	const struct program_card_record
		*cards; /* card_count, numbered as the layout's */
	const struct segment_record
		*segments; /* segment_count, in the order they run */
	const struct hand_off_record *
		hand_offs; /* hand_off_count, in the order of their after_segment */
	const struct expert_pause *
		expert_pauses; /* expert_pause_count, in the order of their after_segment */
	const uint64_t *host_expert_offsets; /* host_expert_count */
	const struct session_range *
		session_ranges; /* session_range_count, by identity ascending */
	const struct window_checkpoint *
		checkpoints; /* checkpoint_count ranges, identical in every program */
	const struct visit_lease *
		leases; /* lease_count; a plan's programs name the same as far as
                                                         their segments reach: the step driver takes the first's */
	struct program_limits limits; /* the plan's */
	uint32_t card_count;
	uint32_t segment_count;
	uint32_t hand_off_count;
	uint32_t row_count; /* the most rows a step of this program carries */
	uint32_t result_card; /* the card that samples */
	uint32_t expert_pause_count;
	uint32_t host_expert_count;
	enum program_kind kind;
	uint32_t lease_count;
	uint32_t session_range_count;
	uint32_t front_segment_count; /* a front step's segments come first; 0: no front steps */
	uint32_t cone_rows; /* a prompt's last rows, which no front step may carry */
	uint32_t checkpoint_count;
	uint32_t draft_segment_first; /* DRAFTS-only tail, or segment_count without one */
	/* of a thin program: the sessions its draft tail drafts for in one step; from 2 on their rounds lie in a table
	 * by session slot at round_offset, else one round does (0 and 1 alike). A BATCH program's: its verifiers */
	uint32_t draft_sessions;
	/* Dedicated FULL variant. A lone prompt ends one row after its live prefix, with at most
	 * program_full_padding(row_count, fitted_padding) inactive rows. Sums and gathers rely on both bounds. */
	bool padded_full;
	bool fitted_padding;
	struct program_cone
		guarded; /* alternative FULL, requires the live flags of every prompt row */
	uint32_t pair_first; /* Two consecutive FULL steps. Zero on every ordinary ladder entry. */
};

/* The sessions that draw in one step of a pipeline which several share (draft_sessions of a thin program) */
#define SHARED_STEP_LEAST_USERS 2u
#define SHARED_STEP_MOST_USERS 4u
/* Such a step in two slabs, for three users or more: a thin program of so many rows, whose results lie as a BATCH
 * step's, an area a slab */
#define SHARED_SLABS_ROWS 16u
#define SHARED_SLABS_LEAST_USERS 3u

/* What a step that several users share costs, so that one more joins only where the step then brings more tokens a
 * second. All zero: every step costs the same. */
struct shared_step_prices {
	double visit_us[SHARED_STEP_MOST_USERS +
			1u]; /* the drafting card's time with full rows, by users */
	double slabs_us
		[SHARED_STEP_MOST_USERS +
		 1u]; /* the same in two slabs, however many of their rows are taken; 0: never */
	double row_us; /* less for each row below the step's most */
	double wait_us,
		lane_wait_us, /* the rest of the time between two steps, without a prompt and on the lane beside one */
		slabs_lane_wait_us; /* the lane's behind a step in two slabs */
};

_Static_assert(sizeof(struct hand_off_record) == HAND_OFF_BYTES,
	       "a hand-off has no padding");
_Static_assert(sizeof(struct segment_record) == SEGMENT_BYTES,
	       "a segment has no padding");
_Static_assert(sizeof(struct expert_pause) == EXPERT_PAUSE_BYTES,
	       "an expert pause has no padding");
_Static_assert(sizeof(struct step_view) == STEP_VIEW_BYTES,
	       "a view has no padding");
_Static_assert(sizeof(struct session_range) == SESSION_RANGE_BYTES,
	       "a session range has no padding");
_Static_assert(sizeof(struct window_checkpoint) == WINDOW_CHECKPOINT_BYTES,
	       "a window checkpoint has no padding");
_Static_assert(sizeof(struct visit_lease) == VISIT_LEASE_BYTES,
	       "a lease has no padding");
/* The most tokens a program's sampling takes: the bound of a request's top_k, which the front ends check;
 * the sampler takes at least as many (sampler.c asserts it). */
#define PROGRAM_MOST_VOCABULARY 2097152u /* 2^21 tokens */

#define PROGRAM_BATCH_COSTS \
	10u /* --batch_rows: BATCH programs in place of the thin ones (model_program.h) */

#endif
