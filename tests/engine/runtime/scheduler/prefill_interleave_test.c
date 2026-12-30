/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Stateful host model: a decoding session beside WIDE/FULL chunks, in each prompt order, with both decode drivers.
 * The actual engine/driver must keep solo token and logit bits and give decoders a round between bounded chunks.
 * A row's bits are its program's forms, as on the cards (row_form): a thin step's (BATCH's thin bits), a chunk of
 * STEP_WIDE_LEAST_ROWS (the decode products' forms) or a longer chunk's (the prefill products'), so a prompt row
 * that a decoders' step takes where solo runs it in a chunk parts from solo. Such a step is one without reserved
 * prefill (prefill_order and prefill_first 0; a decode cap reserves none): there --prefill_prompt_chunks=1 keeps
 * solo bits, and 0 parts the prompt from solo (prompt_chunks_needed; TP4_A4NX's cards: 16 of 16 staggered at 1).
 * With a decode lane (step.h's step_lane_attach; lane_beside) the decoders' steps fly on the card's second queue over
 * areas of their own while a prompt is read (lane_turns_run), and every order keeps solo bits.
 * A prompt that goes on from a slot's kept tokens (kept_prefixes_run) keeps its cold read's bits where the server keeps
 * fewer than a chunk's rows, whatever the slot ran before. */
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/runtime/scheduler/scheduler_internal.h"
#include "engine/backend/fill_records.h"
#include "engine/program/step_records.h"
#include "engine/runtime/step/step.h"
#include "engine/input/image/request_images.h"
#include "engine/runtime/step/step_images.h"
#include "support/step_model_numbers.h"
#include "support/engine_model_numbers.h"
#include "support/host_memory_backend.h"
#include "engine/library/prepare_checks.h"
#include "models/model_encoder.h"

#define SESSIONS 5u
#define SHORT_OWNERS (SESSIONS - 1u)
#define LONG_SLOT SHORT_OWNERS
#define SWITCH_VALUES 2u
#define ENDING_PROMPTS 2u /* prompt_ends_run: the short one and the long one */
#define BURST_ROUNDS 4u
#define PIPELINE_DEPTH 2u
#define CONTEXT 8192u
#define CHUNK_ROWS 512u
#define CROWD 101u /* shared_crowd_run: more prompts than a flight has owners */
#define CROWD_ROWS \
	1024u /* and its largest chunk, which holds more of their runs than that */
#define SLICE_ROWS STEP_FULL_GRANULE_ROWS
#define THIN_ROWS LINEAR_MAXIMUM_ROWS
#define BESIDE_WORDS 1u /* a second form's launches: the record's word_count */
#define FORMS_STEPS \
	6u /* form_changes_run: the long prompt's chunks before the decoder comes */
#define FORMS_LIMIT 5u /* and the decoder's tokens */
#define FORMS_WAIT_MS \
	100 /* beside a decode lane: without an event so long, the decoder waits for the prompt's next step */
#define FORMS_CHANGES 2u /* the chunks' forms': as it begins, as it ends */
#define FORMS_SIDES 3u /* form_sides_run's cases */
#define ROUND_STEPS 2u /* form_void_run: the steps of a decoder's round */
#define ROUND_DRAFTS 5u /* and its drafts */
#define ROUND_END_ROW   \
	(SHORT_PROMPT + \
	 10u) /* first of its round's four, two a step: behind the prompt, a probe's two, a round's four */
#define CHUNK_SIZES 5u /* with ladder_halves, else three */
#define LADDER_SIZES 3u
#define HALVING 2u
#define BATCH_SIZES 8u
#define BATCH_ROWS 48u
#define BATCH_FOUR_ROWS \
	24u /* batch_menu_kept at four sessions and five draft positions */
#define BATCH_SLOTS                    \
	(STEP_BATCH_MAXIMUM_SESSIONS + \
	 1u) /* eight readers behind the held step */
#define BATCH_CAP 1024u
#define BATCH_SHORT 40u
#define BATCH_LONG 2700u
#define PROGRAMS (1u + 2u * BATCH_SIZES)
#define SEGMENTS 4u /* a thin step's, with the draft's (draft_rounds) */
#define STEP_OFFSET 0u
#define MOST_ROWS 2048u /* of a chunk: image_windows_run's */
#define SESSION_OFFSET 36864u
#define IMAGES_OFFSET 45056u /* with takes_images: each session's record */
#define IMAGE_RECORD_BYTES 16u
#define RESULT_OFFSET 49152u
#define ROUND_OFFSET     \
	(RESULT_OFFSET + \
	 256u) /* the draft's round, behind a thin step's rows */
#define VIEWS_OFFSET 69632u
#define STATE_OFFSET 126976u
#define ROW_VALUES_OFFSET \
	(STATE_OFFSET + (size_t)(CROWD * CONTEXT) * sizeof(uint32_t))
#define LANE_AREAS /* the lane's step, sessions, result and row values, as far behind the card's */ \
	(ROW_VALUES_OFFSET + MOST_ROWS * sizeof(uint32_t))
#define ARENA_BYTES (2u * LANE_AREAS)
#define LANE_CARD TEST_HOST_MEMORY_BACKEND_LANE(0u)
#define VIEW_BYTES (STEP_BLOCK_BYTES_VALUE + THIN_ROWS * STEP_ROW_BYTES_VALUE)
#define VIEWS (MOST_ROWS / THIN_ROWS)
#define VOCABULARY 257u
#define END_TOKEN (VOCABULARY - 1u)
#define LONG_PROMPT 6000u
#define SHORT_PROMPT 5u
#define SHORT_LIMIT \
	600u /* exceeds the event queue: the decoder cannot finish before the long submit */
#define LONG_LIMIT 8u
#define WARM_TOKENS 8u
#define EVENTS (SHORT_LIMIT + 1u)
#define WAIT_NS 60000000000ull /* no case waits it out, nor WAIT_MS */
#define WAIT_MS 60000
#define WAKE_TURNS 1000u /* wakes_kept_run: its requests */
#define WAKE_SECONDS 60 /* and the most for each */
#define SEAM_SLOT \
	1u /* request_before_sleep_run: the request that the seam submits */
#define SEAM_REQUESTS 2u
#define HASH_MULTIPLIER 16777619u
#define LOGIT_MASK 0x007fffffu
#define LOGIT_BASE 0x3f800000u
#define DELAY_NS 100000l
#define CHUNK_DELAY_NS 10000000l
#define AWAITED_DELAY_NS \
	50000000l /* prompts_together_run: a launch of the decoder's while the prompts are to come */
#define AWAITED_DRAWS_MOST \
	2u /* the step in flight as they come and the one that takes off beside their first */
#define LATER_ROUNDS 3u /* later_prompts_run: prompts a slot */
#define WINDOWS_OFFSET /* prompt_ends_run: the checkpoints, where the lane's part leaves the sessions' states out */ \
	(LANE_AREAS + STATE_OFFSET)
#define WINDOW_ROWS 128u
#define FOLLOWER_POLLS \
	5000u /* its wait for the step behind a prompt's end, DELAY_NS each */
#define TEST_SHARE 50u
#define SHARE_ROUNDS_LEAST \
	20u /* a chunk, as a mean over the prompt: its 10 ms are 33 rounds' of three launches */
#define SHARE_CLOCK_START 1000000000ull /* no time is 0 */
#define PREFILL_MARGIN 127u
#define AMID_LONG_SLOT \
	2u /* the prompt's slot with decoders on both sides (amid_decoders) */
#define SECOND_LONG_SLOT \
	1u /* concurrent_prompts_run: the other prompt, the slot right after the decoder's */
#define FILL_SLOT \
	2u /* lead_prompts_run: the slot of a short prompt ahead of its two */
#define NO_SLOT CROWD
#define KEPT_SLOT 1u /* kept_prefixes_run: the slot of its prompts */
#define KEPT_LIMIT 4u /* and the tokens each draws */
#define KEPT_PROMPTS 8u
#define KEPT_PAIR 2u /* the prompts of an ordered pair, one behind the other */
#define CHATS 4u /* chat_turns_run: its prompts */
#define CHAT_ROWS 1024u /* its wide chunk, and the new rows of chats alike */
#define CHAT_KEPT (CHAT_ROWS + CHAT_ROWS)
#define LEAST_CHUNK_ROWS 64u
#define CHAT_LONG_ROWS (CHAT_KEPT - LEAST_CHUNK_ROWS)
#define CHAT_CONE_ROWS \
	2414u /* with PREFILL_MARGIN PP5's last 2,541 rows, which go in full chunks */
/* image_windows_run: small images, each behind a row of text, and text behind the last; a window holds the rows of
 * IMAGE_RESIDENT of them */
#define IMAGE_TOKEN (VOCABULARY - 2u)
#define IMAGE_TOKENS 20u
#define IMAGE_STRIDE (1u + IMAGE_TOKENS)
#define IMAGE_RESIDENT MODEL_IMAGE_RESIDENT_MOST
#define IMAGE_ROWS \
	MOST_ROWS /* of a session's embeddings: the spans bound its window */
#define IMAGE_WINDOW_ROWS (IMAGE_RESIDENT * IMAGE_STRIDE)
#define IMAGE_PROMPT (IMAGE_MAX_IMAGES * IMAGE_STRIDE + 640u)
#define IMAGE_SLOT 0u
#define IMAGE_PROMPTS 2u /* that prompt and one of text */
#define ENCODE_VALUE 4u /* its launch's, behind the segments' */
#define IMAGE_QUEUE TEST_HOST_MEMORY_BACKEND_QUEUE(BACKEND_QUEUE_IMAGES, 0u)
#define IMAGE_LOOKS \
	4u /* with images_queued: the looks at an image before its mark passes */
#define IMAGE_LOOKS_LONG \
	1000u /* images_cancelled_run: an image long in the air */
#define IMAGE_MODES 3u /* no encoder, its images in turns, on their queue */
#define IMAGE_FAULT 3u /* images_failed_run: the image that fails */
/* concurrent_prompts_run: the other prompt's rows still to run when one draws (one after the other: LONG_PROMPT) */
#define BEHIND_ROWS_MOST (2u * CHUNK_ROWS)
#define LEAD_CHUNKS 2u /* lead_prompts_run: the lead prompt's chunks a turn */
#define LEAD_GAIN_STEPS \
	3u /* lead_prompts_run: the lead's first token at least so many steps sooner than in turns */
#define LEAD_SLACK_STEPS \
	1u /* lead_prompts_run: the other's first token at most so many steps later */
#define SHARED_FEWER_STEPS \
	8u /* shared_chunks_run: the prompts' steps with shared chunks, at least so many fewer than with their own */
#define TURNS_MOST_SLOTS \
	STEP_BATCH_MOST_SLOTS /* batch_turns_run: its sessions at most */
#define TURNS_TWO_STEPS \
	(2u * STEP_BATCH_MAXIMUM_SESSIONS) /* decoders that fill two steps */
#define CONCURRENT_PROMPTS 2u /* and its long prompts */
#define SHARE_MODES 3u /* own chunks, shared ones, shared and mixed ones */
#define SHARE_FORMS \
	3u /* shared_chunks_run: own chunks, shared ones, shared ones with ladder_halves */
#define MIXED_DECODERS \
	3u /* mixed_chunks_run: no decoder, one in turns with the prompts, one in its lane */
#define MIXED_ALL \
	SHORT_OWNERS /* its last case: every short prompt together, not one of them */
#define MIXED_LONGEST \
	2u /* mixed_chunks_run: the slot of its longest short prompt */
#define MIXED_THIN_ROWS \
	(2u *           \
	 THIN_ROWS) /* a prompt of so many tokens goes in thin steps alone */
#define MIXED_LATER_STEPS \
	1u /* the long prompt's own steps at most so many more */
#define MIXED_FIRST_PROMPTS 3u /* mixed_first_run: two long ones, a short one */
#define MIXED_SHORT_SLOT 0u /* the short one's slot */
#define MIXED_SHORT_TOKENS 13u /* two thin steps */
#define MIXED_SHORT_STEPS \
	5u /* its first token by this step; and no long prompt waits longer */
#define MIXED_FOLLOWER_KEPT \
	900u /* mixed_follower_run: the first turn's tokens */
#define MIXED_FOLLOWER_ROWS 101u /* and the follow-up's */
#define BOUND_SLOT \
	2u /* shared_bound_run: the later prompt's slot, behind a decoder's and a short prompt's */
#define BOUND_PROMPT \
	1000u /* and its tokens: a pipeline depth's part is less than a largest chunk */
#define TURN_PROMPTS \
	2u /* lane_turns_run: its long prompts, one after the other */
#define TURN_QUEUES 2u /* the card's own queue, the lane */
#define TURN_WARMS \
	2u /* times WARM_TOKENS of each decoder before its queue counts */
#define TURN_CHANGES_MOST \
	(TURN_QUEUES *    \
	 TURN_PROMPTS) /* a decoder's changes of queue: to the lane and back, a prompt */
#define TURN_WAIT_MS \
	1 /* for an event, between two looks whether a launch is held */
#define REQUIRE(condition)                                             \
	do {                                                           \
		if (!(condition)) {                                    \
			(void)fprintf(stderr, "%s:%d: %s\n", __FILE__, \
				      __LINE__, #condition);           \
			exit(1);                                       \
		}                                                      \
	} while (0)

#define FORM_SALT \
	0x9e3779b9u /* a row's value moved by its form's number times this (row_form) */

enum operation { FRONT, TARGET, HEAD, DRAFT };
enum follower { /* prompt_ends_run */
		FOLLOWER_NONE,
		FOLLOWER_KEPT,
		FOLLOWER_OTHER,
		FOLLOWERS
};
enum row_form { FORM_THIN, FORM_SHORT_CHUNK, FORM_LONG_CHUNK };
/* lane_turns_run: the launch behind which its queue waits. The first six in the order of the queues and, a queue, of a
 * thin step's launches */
enum turn_point {
	POINT_CARD_FRONT,
	POINT_CARD_TARGET,
	POINT_CARD_HEAD,
	POINT_LANE_FRONT,
	POINT_LANE_TARGET,
	POINT_LANE_HEAD,
	POINT_CHUNK, /* a chunk's first launch */
	POINT_LAST, /* the last one of the step with the long prompt's last row */
	POINT_NONE,
	TURN_POINTS
};
struct trace {
	struct generation_event events[EVENTS];
	uint32_t count;
};
struct fixture {
	struct device_card *card, *lane_card;
	struct step_driver *driver;
	struct inference_engine *engine;
	struct engine_description_record
		description; /* what made it: the engine's own copy points into the engine */
	struct execution_program programs[PROGRAMS], lane_program;
	struct program_card_record cards[PROGRAMS], lane_record;
	struct kernel_launch launches[PROGRAMS][SEGMENTS];
	/* second_forms: the chunks' second forms (step_beside_programs_attach), whose launches say so (BESIDE_WORDS) */
	struct execution_program beside[PROGRAMS];
	struct program_card_record beside_cards[PROGRAMS];
	struct kernel_launch beside_launches[PROGRAMS][SEGMENTS];
	const struct execution_program *beside_pointers[PROGRAMS];
	struct segment_record segments[PROGRAMS][SEGMENTS];
	struct step_view views[VIEWS];
	const struct execution_program *pointers[PROGRAMS];
	uint32_t short_draws[CROWD], during_prefill[CROWD];
	uint32_t waiting_chunks[CROWD], most_waiting_chunks[CROWD];
	uint32_t long_slot;
	uint32_t second_slot; /* concurrent_prompts_run's second prompt; NO_SLOT elsewhere */
	uint32_t front_steps, drawn_steps[CROWD],
		prompt_rows[CROWD]; /* the steps so far; each prompt's first drawing row's step (0: none) and rows */
	uint32_t behind_rows; /* the other prompt's rows still to run when the first prompt draws (UINT32_MAX: none) */
	uint32_t pending_chunks, most_chunks, largest_chunk;
	uint32_t rounds_since_chunk, fewest_chunk_rounds;
	bool had_chunk;
	bool long_started, long_drawn;
	atomic_bool
		is_held; /* prompts_together_run: the card waits while the prompts are submitted */
	atomic_bool is_awaiting; /* from then to the first row of theirs */
	atomic_uint held_step; /* the step whose launch waits, counted from 1 */
	uint32_t holding_slot,
		holding_draw; /* is_held is set by this decoder's draw of this number (0: by none) */
	atomic_bool holds_chunks,
		is_begun; /* mixed_prompts_open: a chunk stays on the card; one is or was there */
	atomic_uint steps_let; /* holds_chunks: steps that pass */
	atomic_bool has_chunk_waited; /* and whether one behind them has waited */
	atomic_bool holds_mixed,
		is_mixed; /* mixed_chunks_run: its first mixed chunk stays on the card; is there */
	uint32_t awaited_draws; /* the decoder's draws meanwhile */
	atomic_bool holds_shared, shared_waiting;
	uint32_t shared_thin;
	uint32_t shared_steps; /* the chunks that held rows of several prompts */
	uint32_t most_prompts; /* and the most prompts of one */
	uint32_t mixed_steps; /* the chunks that held front rows behind others */
	uint32_t first_draws
		[CROWD]; /* each slot's first drawing row's step; 0: none yet */
	uint32_t long_steps; /* the steps with rows of long_slot's prompt */
	uint32_t form_chunks
		[SWITCH_VALUES]; /* the chunks in the first form, in the second */
	uint32_t form_changes; /* the chunks in another form than the one before */
	bool last_beside; /* the form of the last one */
	uint32_t steps_beside,
		most_steps_beside; /* the steps in a row without, while it is read, and the most */
	uint32_t most_rows; /* the most rows of a chunk */
	uint32_t image_rows; /* the most rows of IMAGE_SLOT's prompt in one */
	atomic_uint encoded; /* the images encoded */
	atomic_uint held_image; /* the image whose encoding waits while is_held */
	uint32_t encoded_beside; /* of them, those begun with a step in flight */
	uint32_t ends_followed; /* prompt_ends_run: prompt ends on the card with the next step already in flight */
	atomic_bool
		awaits_stop; /* the first of them stays on the card until its session is stopped */
	atomic_bool is_ending; /* and is there */
	bool has_void; /* form_void_run: the next step is void, and stays until the prompt's first chunk is in flight */
	uint64_t submitted; /* flights_reached's: the steps submitted by its last look */
	atomic_uint
		turn_point, /* lane_turns_run: the queue waits behind a launch of this kind (enum turn_point; from the
			     * open: none), with the number of the wait, in TURN_POINTS */
		point_held; /* the one that a queue waits at, or did */
	atomic_uint lane_draws, /* the decoders' draws on the lane */
		card_draws; /* and on the card's queue while long_slot's prompt is read */
	uint32_t last_queue[CROWD]; /* a decoder's queue at its last draw */
	atomic_uint queue_changes
		[CROWD]; /* and how often it was another than before */
};
static uint32_t prompt[LONG_PROMPT], image_prompt[IMAGE_PROMPT];
static struct backend_operations
	test_backend; /* the host memory's, which takes back a failed queue's staging too */
static const struct step_model_numbers step_numbers = {
	.kept_granule = TEST_STEP_KEPT_GRANULE,
	.image_token_id = IMAGE_TOKEN,
	.limits_identity = test_step_limits_identity,
};
static uint32_t
	lane_beside; /* for the next open: step_lane_attach's most_beside; 0: no lane */
static bool
	takes_images; /* for the next open: the driver with an image encoder, so that every command first has an images
			 turn, as a model with a tower gives it */
static bool
	lone_head; /* a step of one row draws by another form of the head, as --tp_head_mma's THIN steps do */
static uint32_t
	decode_share, /* for the next open: prefill_decode_share, with chunks of CHUNK_DELAY_NS a launch */
	lane_share; /* for open_turns: prefill_decode_share beside a lane, on the system's clock */
static bool second_forms =
	true; /* for the next open: the chunks have second forms (chunk_yields) */
static bool
	engine_is_timed; /* and the engine has share_runs' clock (a build with checks) */
static bool
	keeps_windows; /* for the next open: programs with a checkpoint of each session's last rows */
static bool
	images_queued; /* for the next open: that encoder's images on a queue of their own (--image_queue) */
static uint32_t image_looks =
	IMAGE_LOOKS; /* and the looks at each before its mark passes */
static bool takes_failures; /* for take: a command may end with a failure */
static uint32_t
	image_records; /* the sessions' records written so far: each lands every flight first */
static uint32_t lead_chunks; /* for the next open: prefill_lead_chunks */
static struct kernel_launch image_launch; /* an image's: it counts */
static const struct chat_images
	*slot_images; /* for submit: the images of IMAGE_SLOT's prompt */
static bool chat_turns,
	chat_cone; /* for the next open: prefill_chat_turns; a cone of CHAT_CONE_ROWS */
static uint32_t step_rows =
	THIN_ROWS; /* BATCH_ROWS with the exact tail programs */
static bool
	padded_end; /* add the dedicated FULL programs for a cold text prompt */
static bool shared_chunks; /* for the next open: prefill_shared_chunks */
static bool
	ladder_halves; /* for the next open: --prefill_ladder_halves' programs */
static uint32_t
	mixed_chunks; /* and with it: prefill_mixed_chunks, with the cone's flags */
static enum cmp_order_code
	sums_order; /* for the next open: the programs' CMP order */
static bool
	one_form; /* every program of one form, as PP5's: a row's bits its own at any row count */
static uint32_t
	session_count = SESSIONS,
	chunk_rows =
		CHUNK_ROWS; /* for the next open: its sessions and its largest chunk */
static bool
	draft_rounds; /* for the next open: thin steps draft, a lone session's round in up to ROUND_STEPS steps */
static int32_t end_position =
	-1; /* slot 0's row there draws the end token (form_void_run); -1: none */
static const uint32_t *
	prompt_lengths; /* for submit: each slot's prompt tokens; NULL: a long or a short prompt */

static bool is_long(const struct fixture *fixture, uint32_t slot)
{
	if (step_rows != THIN_ROWS)
		return slot != 0;
	return slot == fixture->long_slot || slot == fixture->second_slot;
}
static const uint32_t amid_decoders[] = { 0u, 1u, 3u };

/* The forms of a launch's program, by its rows (its grid): THIN_ROWS a thin step's, up to STEP_WIDE_LEAST_ROWS a
 * short chunk's, more a long chunk's. */
static enum row_form row_form(const struct kernel_launch *launch)
{
	return one_form || launch->grid[0] <= step_rows ? FORM_THIN :
	       launch->grid[0] == STEP_WIDE_LEAST_ROWS ||
			       (step_rows != THIN_ROWS &&
				launch->grid[0] % SLICE_ROWS != 0) ?
							  FORM_SHORT_CHUNK :
							  FORM_LONG_CHUNK;
}

/* named_chunks_run: the first and the last row of a chunk, those that ran on the card and those that were expected */
#define NAMED_MOST 256u
struct chunk_ends {
	struct step_row_record first, last;
	uint32_t row_count;
};
static struct chunk_list {
	struct chunk_ends chunks[NAMED_MOST];
	atomic_uint count;
} chunks_run;

static void chunk_listed(struct chunk_list *list, const void *rows,
			 uint32_t row_count)
{
	const uint32_t at = atomic_load(&list->count);
	if (at == NAMED_MOST)
		return;
	struct chunk_ends *const chunk = &list->chunks[at];
	const size_t last = (size_t)(row_count - 1u) * STEP_ROW_BYTES_VALUE;
	memcpy(&chunk->first, rows, sizeof(chunk->first));
	memcpy(&chunk->last, (const unsigned char *)rows + last,
	       sizeof(chunk->last));
	chunk->row_count = row_count;
	atomic_store(&list->count, at + 1u);
}

/* The prompts whose rows a chunk of row_count rows holds; 0 when a run of one of several does not begin and end on a
 * kept granule (a half-written pool entry would cross it). */
static uint32_t chunk_prompts(const unsigned char *rows, uint32_t row_count)
{
	uint32_t prompts = 1;
	bool is_whole = true;
	struct step_row_record first, last;
	memcpy(&first, rows, sizeof(first));
	last = first;
	for (uint32_t row = 1; row < row_count; row++) {
		struct step_row_record own;
		memcpy(&own, rows + (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		if (own.session_slot != last.session_slot) {
			prompts++;
			is_whole = is_whole &&
				   ((uint32_t)own.position |
				    ((uint32_t)last.position + 1u)) %
						   TEST_STEP_KEPT_GRANULE ==
					   0;
		}
		last = own;
	}
	return prompts == 1u || (is_whole &&
				 (uint32_t)first.position %
						 TEST_STEP_KEPT_GRANULE ==
					 0) ?
		       prompts :
		       0u;
}

/* The front rows of a chunk behind its first row, which is none, each with a cone of no decoder layer; UINT32_MAX for
 * rows that are no chunk's: a front chunk's others, or front rows at all without prefill_mixed_chunks. */
static uint32_t chunk_mixed_rows(const unsigned char *rows, uint32_t row_count)
{
	uint32_t fronts = 0;
	bool is_front = false;
	for (uint32_t row = 0; row < row_count; row++) {
		struct step_row_record own;
		memcpy(&own, rows + (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		const bool own_front = (own.flags & STEP_ROW_FRONT) != 0;
		is_front = row == 0 ? own_front : is_front;
		if ((is_front && !own_front) ||
		    (!is_front && own_front &&
		     (!mixed_chunks || (own.flags & STEP_ROW_CONE) == 0 ||
		      STEP_ROW_CONE_LAYERS(own.flags) != 0)))
			return UINT32_MAX;
		fronts += !is_front && own_front ? 1u : 0u;
	}
	return fronts;
}

/* Whether a row of the step is the last of a short prompt. */
static bool ends_short_prompt(const struct step_block *block,
			      const unsigned char *arena)
{
	for (uint32_t row = 0; row < block->row_count; row++) {
		struct step_row_record own;
		memcpy(&own,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		if (own.session_slot != LONG_SLOT &&
		    own.position == (int32_t)SHORT_PROMPT - 1)
			return true;
	}
	return false;
}

/* Waits until so many steps are in flight and more than submitted ones were submitted in all, by the counts the engine
 * publishes together (landed and in flight), and keeps that sum; false when they never are. */
static bool flights_reached(struct fixture *fixture,
			    const struct timespec *pause, uint32_t flights,
			    uint64_t submitted)
{
	struct engine_stats stats = { 0 };
	bool reached = false,
	     waits = engine_stats_tables(&stats, session_count) == STATUS_OK;
	for (uint32_t poll = 0; poll < FOLLOWER_POLLS && waits; poll++) {
		waits = engine_stats_counters(fixture->engine, &stats) ==
			STATUS_OK;
		fixture->submitted = stats.steps_landed + stats.flights;
		reached = waits && stats.flights == flights &&
			  fixture->submitted > submitted;
		waits = waits && !reached && nanosleep(pause, NULL) == 0;
	}
	engine_stats_tables_free(&stats);
	return reached;
}

/* Whether a launch is one that lane_turns_run holds at this point */
static bool is_turn_point(uint32_t point, const struct kernel_launch *launch,
			  uint32_t value, bool is_lane,
			  const struct step_block *block,
			  const unsigned char *arena)
{
	if (point == POINT_CHUNK)
		return value == FRONT && launch->grid[0] > step_rows;
	if (point != POINT_LAST)
		return point < POINT_CHUNK &&
		       value + (is_lane ? POINT_LANE_FRONT :
					  POINT_CARD_FRONT) ==
			       point;
	bool is_last = false;
	for (uint32_t row = 0; row < block->row_count && value == HEAD; row++) {
		struct step_row_record own;
		memcpy(&own,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		is_last = is_last || (own.session_slot == LONG_SLOT &&
				      own.position == (int32_t)LONG_PROMPT - 1);
	}
	return is_last;
}

/* A decoder's draw on a queue */
static void queue_draw_counted(struct fixture *fixture, uint32_t slot,
			       bool is_lane)
{
	const uint32_t queue = is_lane ? 1u : 0u;
	atomic_fetch_add(&fixture->lane_draws, queue);
	atomic_fetch_add(
		&fixture->card_draws,
		!is_lane && fixture->long_started && !fixture->long_drawn ? 1u :
									    0u);
	atomic_fetch_add(&fixture->queue_changes[slot],
			 fixture->last_queue[slot] != queue ? 1u : 0u);
	fixture->last_queue[slot] = queue;
}

/* The draft's launch behind a thin step: the round of its DRAFTS row, whose next proposals are tokens 0. Once the row
 * of end_position has drawn, the step stays on the card until awaits_stop goes; the next one is in flight by then. */
static bool round_written(struct fixture *fixture,
			  const struct step_block *block, unsigned char *arena,
			  const struct timespec *pause)
{
	struct step_round round = { .sequence = block->sequence,
				    .proposal_count = ROUND_DRAFTS };
	bool goes_on = false;
	for (uint32_t row = 0; row < block->row_count; row++) {
		struct step_row_record own;
		struct step_row_result drawn;
		memcpy(&own,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		memcpy(&drawn,
		       arena + RESULT_OFFSET + STEP_RESULT_BYTES +
			       row * sizeof(drawn),
		       sizeof(drawn));
		goes_on = (own.flags & STEP_ROW_DRAFTS) != 0 ||
			  (goes_on && (own.flags & STEP_ROW_PROPOSED) != 0 &&
			   own.token_id == round.anchor_token);
		if (!goes_on)
			continue;
		round.session_slot = own.session_slot;
		round.emitted_count++;
		round.anchor_position = own.position + 1;
		round.anchor_token = drawn.token_id;
	}
	memcpy(arena + ROUND_OFFSET, &round, sizeof(round));
	if (round.anchor_token == (int32_t)END_TOKEN) {
		REQUIRE(flights_reached(fixture, pause, ROUND_STEPS, 0));
		fixture->has_void = true;
		atomic_store(&fixture->is_ending, true);
		while (atomic_load(&fixture->awaits_stop))
			REQUIRE(nanosleep(pause, NULL) == 0);
	}
	return round.emitted_count != 0;
}

#if CHECKING_HOOKS_ENABLED
/* share_runs' clock and card: a launch begins once the card is free and takes its time there, a download ends with the
 * launches before it, and only a wait moves the clock, to the end of what it waits for. One thread writes them: the
 * engine's at depth 1, at more the pipeline's worker of the card. */
static _Atomic uint64_t share_clock_ns;
static uint64_t share_card_ns; /* until when the card has work */
static uint64_t share_ends_ns[BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT];

static uint64_t share_clock(void)
{
	return atomic_load(&share_clock_ns);
}

MUST_CHECK static result_status
share_download_begin(struct device_card *card, uint64_t arena_byte_offset,
		     void *page_locked_destination, uint64_t byte_count,
		     uint64_t *ticket_out)
{
	const result_status status = test_host_memory_backend.download_begin(
		card, arena_byte_offset, page_locked_destination, byte_count,
		ticket_out);
	if (status == STATUS_OK)
		share_ends_ns[*ticket_out % BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT] =
			share_card_ns;
	return status;
}

static void share_clock_moved(uint64_t end)
{
	if (end > share_clock())
		atomic_store(&share_clock_ns, end);
}

MUST_CHECK static result_status share_upload_wait(struct device_card *card,
						  uint64_t ticket,
						  uint64_t wait_limit)
{
	const result_status status =
		test_host_memory_backend.upload_wait(card, ticket, wait_limit);
	if (status == STATUS_OK)
		share_clock_moved(
			share_ends_ns[ticket %
				      BACKEND_MAXIMUM_UPLOADS_IN_FLIGHT]);
	return status;
}

MUST_CHECK static result_status share_launch_wait(struct device_card *card,
						  uint64_t wait_limit)
{
	share_clock_moved(share_card_ns);
	return test_host_memory_backend.launch_wait(card, wait_limit);
}
#endif

/* A launch takes its time: with decode_share on share_runs' card, where the build lets a test give the engine a clock,
 * else a sleep. */
static bool launch_passed(long delay_ns)
{
#if CHECKING_HOOKS_ENABLED
	if (decode_share != 0) {
		const uint64_t now = share_clock();
		share_card_ns = (share_card_ns > now ? share_card_ns : now) +
				(uint64_t)delay_ns;
		return true;
	}
#endif
	const struct timespec delay = { 0, delay_ns };
	return nanosleep(&delay, NULL) == 0;
}

static bool model_run(const struct kernel_launch *launch, uint32_t card,
		      unsigned char *memory, uint64_t bytes, void *context)
{
	struct fixture *const fixture = context;
	struct step_block block;
	struct fill_record record;
	memcpy(&record, launch->argument, sizeof(record));
	const struct timespec held = { 0, DELAY_NS };
	if (record.value == ENCODE_VALUE) {
		if (card != (images_queued ? IMAGE_QUEUE : 0u))
			return false;
		fixture->encoded++;
		/* the encoder's launches run on the thread that keeps the count */
		fixture->encoded_beside +=
			engine_has_flights(fixture->engine) ? 1u : 0u;
		/* for the other prompt (image_prompts_take) or a cancel (images_cancelled_run) */
		while (fixture->encoded == fixture->held_image &&
		       atomic_load(&fixture->is_held))
			if (nanosleep(&held, NULL) != 0)
				return false;
		return true;
	}
	/* the areas of a step are its queue's, the sessions' states the card's */
	unsigned char *const arena =
		memory + (card == LANE_CARD ? LANE_AREAS : 0u);
	memcpy(&block, arena + STEP_OFFSET, sizeof(block));
	if ((card != 0 && card != LANE_CARD) || bytes != ARENA_BYTES ||
	    block.row_count == 0 || block.row_count > chunk_rows)
		return false;
	const uint32_t point = atomic_load(&fixture->turn_point);
	if (is_turn_point(point % TURN_POINTS, launch, record.value,
			  card == LANE_CARD, &block, arena))
		atomic_store(&fixture->point_held, point);
	while (atomic_load(&fixture->is_held)) {
		atomic_store(&fixture->held_step,
			     fixture->front_steps +
				     (record.value == FRONT ? 1u : 0u));
		fixture->is_awaiting = true;
		if (nanosleep(&held, NULL) != 0)
			return false;
	}
	if (!launch_passed(decode_share != 0 && launch->grid[0] > step_rows ?
				   CHUNK_DELAY_NS :
			   fixture->is_awaiting && card == LANE_CARD ?
				   AWAITED_DELAY_NS :
				   DELAY_NS))
		return false;
	if (fixture->has_void && record.value == FRONT) {
		fixture->has_void = false;
		REQUIRE(flights_reached(fixture, &held, ROUND_STEPS,
					fixture->submitted));
	}
	if (record.value == TARGET)
		return true;
	if (record.value == DRAFT)
		return round_written(fixture, &block, arena, &held);
	if (keeps_windows && record.value == HEAD && card == 0 &&
	    ends_short_prompt(&block, arena)) {
		fixture->ends_followed +=
			flights_reached(fixture, &held, PIPELINE_DEPTH, 0) ?
				1u :
				0u;
		atomic_store(&fixture->is_ending, true);
		while (atomic_load(&fixture->awaits_stop))
			if (nanosleep(&held, NULL) != 0)
				return false;
	}
	/* The BATCH sampler writes a header even for an empty slab. */
	for (uint32_t first = 0; record.value == HEAD && first < step_rows;
	     first += THIN_ROWS) {
		const uint32_t left =
			first < block.row_count ? block.row_count - first : 0u;
		const struct step_result header = {
			block.sequence, left < THIN_ROWS ? left : THIN_ROWS, 0
		};
		memcpy(arena + RESULT_OFFSET +
			       (size_t)first / THIN_ROWS *
				       STEP_BATCH_SLAB_RESULT_BYTES,
		       &header, sizeof(header));
	}
	bool draws_short = false;
	fixture->front_steps += record.value == FRONT ? 1u : 0u;
	if (record.value == FRONT && launch->grid[0] > step_rows) {
		const uint32_t prompts = chunk_prompts(
			arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE,
			block.row_count);
		const uint32_t mixed = chunk_mixed_rows(
			arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE,
			block.row_count);
		if (prompts == 0 || mixed == UINT32_MAX)
			return false;
		chunk_listed(&chunks_run,
			     arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE,
			     block.row_count);
		const bool is_beside = record.word_count == BESIDE_WORDS;
		fixture->form_changes +=
			(fixture->form_chunks[0] != 0 ||
			 fixture->form_chunks[1] != 0) &&
					is_beside != fixture->last_beside ?
				1u :
				0u;
		fixture->form_chunks[is_beside ? 1u : 0u]++;
		fixture->last_beside = is_beside;
		fixture->mixed_steps += mixed != 0 ? 1u : 0u;
		if (mixed != 0)
			atomic_store(&fixture->is_mixed, true);
		atomic_store(&fixture->is_begun, true);
		while ((atomic_load(&fixture->holds_chunks) &&
			fixture->front_steps >
				atomic_load(&fixture->steps_let)) ||
		       (mixed != 0 && atomic_load(&fixture->holds_mixed))) {
			atomic_store(&fixture->has_chunk_waited, true);
			if (nanosleep(&held, NULL) != 0)
				return false;
		}
		while (prompts > 1u && atomic_load(&fixture->holds_shared)) {
			atomic_store(&fixture->shared_waiting, true);
			if (nanosleep(&held, NULL) != 0)
				return false;
		}
		fixture->shared_steps += prompts > 1u ? 1u : 0u;
		fixture->most_prompts = prompts > fixture->most_prompts ?
						prompts :
						fixture->most_prompts;
		fixture->most_rows = block.row_count > fixture->most_rows ?
					     block.row_count :
					     fixture->most_rows;
	}
	uint32_t first_slot = NO_SLOT;
	bool shared_thin = false;
	uint32_t image_rows = 0;
	bool holds_long = false;
	for (uint32_t row = 0; row < block.row_count; row++) {
		struct step_row_record own;
		uint32_t value = 0;
		memcpy(&own,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)(row * STEP_ROW_BYTES_VALUE),
		       sizeof(own));
		if (own.session_slot >= session_count || own.position < 0 ||
		    (uint32_t)own.position >= CONTEXT)
			return false;
		if (record.value == FRONT) {
			if (row == 0)
				first_slot = own.session_slot;
			if (step_rows != THIN_ROWS &&
			    block.row_count == step_rows &&
			    first_slot != own.session_slot && !shared_thin) {
				fixture->shared_thin++;
				shared_thin = true;
			}
			image_rows += own.session_slot == IMAGE_SLOT ? 1u : 0u;
			holds_long = holds_long ||
				     own.session_slot == fixture->long_slot;
			if ((own.flags & STEP_ROW_LOGITS) != 0 &&
			    fixture->first_draws[own.session_slot] == 0)
				fixture->first_draws[own.session_slot] =
					fixture->front_steps;
			fixture->image_rows = image_rows > fixture->image_rows ?
						      image_rows :
						      fixture->image_rows;
			const uint64_t state =
				STATE_OFFSET +
				(size_t)(own.session_slot * CONTEXT) *
					sizeof(uint32_t);
			if (own.position != 0)
				memcpy(&value,
				       memory + state +
					       ((uint32_t)own.position - 1u) *
						       sizeof(value),
				       sizeof(value));
			value = ((value ^ (uint32_t)own.token_id) +
				 (uint32_t)row_form(launch) * FORM_SALT) *
				HASH_MULTIPLIER;
			memcpy(memory + state +
				       (uint32_t)own.position * sizeof(value),
			       &value, sizeof(value));
			memcpy(arena + ROW_VALUES_OFFSET + row * sizeof(value),
			       &value, sizeof(value));
			fixture->long_started = fixture->long_started ||
						own.session_slot ==
							fixture->long_slot;
			fixture->is_awaiting = fixture->is_awaiting &&
					       own.session_slot == 0;
			fixture->awaited_draws +=
				fixture->is_awaiting && (own.flags &
							 STEP_ROW_LOGITS) != 0 ?
					1u :
					0u;
			const uint32_t slot = own.session_slot,
				       other = slot == fixture->long_slot ?
						       fixture->second_slot :
						       fixture->long_slot;
			if (is_long(fixture, slot) &&
			    fixture->drawn_steps[slot] == 0) {
				const bool draws =
					(own.flags & STEP_ROW_LOGITS) != 0;
				fixture->prompt_rows[slot]++;
				fixture->drawn_steps[slot] =
					draws ? fixture->front_steps : 0u;
				if (draws && other < NO_SLOT &&
				    fixture->drawn_steps[other] == 0 &&
				    fixture->behind_rows == UINT32_MAX)
					fixture->behind_rows =
						LONG_PROMPT -
						fixture->prompt_rows[other];
			}
			if (!is_long(fixture, own.session_slot) &&
			    (own.flags & STEP_ROW_LOGITS) != 0) {
				/* Decode rows must use their own prepared program. */
				if (launch->grid[0] != step_rows)
					return false;
				fixture->short_draws[own.session_slot]++;
				if (own.position >= (int32_t)SHORT_PROMPT)
					queue_draw_counted(fixture,
							   own.session_slot,
							   card == LANE_CARD);
				if (fixture->holding_draw != 0 &&
				    own.session_slot == fixture->holding_slot &&
				    fixture->short_draws[own.session_slot] ==
					    fixture->holding_draw) {
					fixture->holding_draw = 0;
					atomic_store(&fixture->is_held, true);
				}
				draws_short = true;
				fixture->waiting_chunks[own.session_slot] = 0;
				if (fixture->long_started &&
				    !fixture->long_drawn)
					fixture->during_prefill
						[own.session_slot]++;
				fixture->pending_chunks = 0;
			}
			fixture->long_drawn =
				fixture->long_drawn ||
				(own.session_slot == fixture->long_slot &&
				 (own.flags & STEP_ROW_LOGITS) != 0);
		} else {
			memcpy(&value,
			       arena + ROW_VALUES_OFFSET + row * sizeof(value),
			       sizeof(value));
			const bool draws = (own.flags & STEP_ROW_LOGITS) != 0;
			const uint32_t bits =
				LOGIT_BASE |
				((value ^
				  (lone_head && block.row_count == 1u ? 1u :
									0u)) &
				 LOGIT_MASK);
			const bool ends = own.session_slot == 0 &&
					  own.position == end_position;
			struct step_row_result result = {
				!draws ? STEP_NO_TOKEN :
				ends   ? (int32_t)END_TOKEN :
					 (int32_t)(value % END_TOKEN),
				0.0f
			};
			if (draws)
				memcpy(&result.logit, &bits, sizeof(bits));
			memcpy(arena + RESULT_OFFSET + STEP_RESULT_BYTES +
				       row * sizeof(result) +
				       (size_t)row / THIN_ROWS *
					       STEP_RESULT_BYTES,
			       &result, sizeof(result));
		}
	}
	if (record.value == FRONT && fixture->long_started &&
	    (!fixture->long_drawn || holds_long)) {
		fixture->long_steps += holds_long ? 1u : 0u;
		fixture->steps_beside = holds_long ? 0 :
						     fixture->steps_beside + 1u;
		fixture->most_steps_beside =
			fixture->steps_beside > fixture->most_steps_beside ?
				fixture->steps_beside :
				fixture->most_steps_beside;
	}
	bool active_decoder = false;
	for (uint32_t slot = 0; slot < session_count; slot++)
		active_decoder = active_decoder ||
				 (!is_long(fixture, slot) &&
				  fixture->short_draws[slot] != 0 &&
				  fixture->short_draws[slot] < SHORT_LIMIT);
	if (draws_short && fixture->long_started && !fixture->long_drawn)
		fixture->rounds_since_chunk++;
	if (record.value == FRONT && launch->grid[0] > step_rows &&
	    fixture->long_started && active_decoder) {
		for (uint32_t slot = 0;
		     slot < session_count && !fixture->long_drawn; slot++) {
			if (is_long(fixture, slot) ||
			    fixture->short_draws[slot] == 0 ||
			    fixture->short_draws[slot] == SHORT_LIMIT)
				continue;
			fixture->waiting_chunks[slot]++;
			if (fixture->waiting_chunks[slot] >
			    fixture->most_waiting_chunks[slot])
				fixture->most_waiting_chunks[slot] =
					fixture->waiting_chunks[slot];
		}
		if (fixture->had_chunk && !fixture->long_drawn &&
		    fixture->rounds_since_chunk < fixture->fewest_chunk_rounds)
			fixture->fewest_chunk_rounds =
				fixture->rounds_since_chunk;
		fixture->had_chunk = true;
		fixture->rounds_since_chunk = 0;
		fixture->pending_chunks++;
		fixture->most_chunks = fixture->pending_chunks >
						       fixture->most_chunks ?
					       fixture->pending_chunks :
					       fixture->most_chunks;
		fixture->largest_chunk =
			block.row_count > fixture->largest_chunk ?
				block.row_count :
				fixture->largest_chunk;
	}
	return true;
}

/* An encoder of any image: its kernels none, an image's launch one that counts it, a session's record zeros. */
static struct model_encoder_description
encoder_describe(const struct model_plan *plan)
{
	(void)plan;
	return (struct model_encoder_description){
		.enabled = true,
		.session_offset = IMAGES_OFFSET,
		.session_bytes = IMAGE_RECORD_BYTES,
		.patches_offset = IMAGES_OFFSET,
		.patch_bytes_most = IMAGE_RECORD_BYTES,
		.quantum = 1u,
		.context_token_limit = CONTEXT,
		.session_capacity = session_count,
		.embedding_rows = IMAGE_ROWS,
		.resident_most = IMAGE_RESIDENT
	};
}

MUST_CHECK static result_status
encoder_create(const struct backend_operations *backend,
	       struct device_card *card, uint32_t arithmetic_class,
	       struct model_encoder **encoder_out)
{
	const struct fill_record encodes = { .value = ENCODE_VALUE };
	uint32_t kernel = 0;
	(void)arithmetic_class;
	*encoder_out = NULL;
	const result_status status = backend->kernel_prepare(
		card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
		&kernel);
	prepare_launch_fill(&image_launch, kernel, 1, 1, 1, 0, &encodes,
			    sizeof(encodes));
	return status;
}

static void encoder_destroy(struct model_encoder *encoder)
{
	(void)encoder;
}

static const struct kernel_launch *
encoder_launches(const struct model_encoder *encoder)
{
	(void)encoder;
	return &image_launch;
}

static bool encoder_image_admitted(const struct image_plan *image)
{
	return image->token_count == IMAGE_TOKENS;
}

MUST_CHECK static result_status
encoder_image_prepare(struct model_encoder *encoder,
		      const struct model_plan *plan,
		      const struct image_plan *image, uint32_t slot,
		      uint32_t embedding_row, uint32_t *launch_count_out)
{
	(void)encoder;
	(void)plan;
	*launch_count_out = 1u;
	return slot == IMAGE_SLOT && embedding_row + image->token_count <=
					     IMAGE_ROWS ?
		       STATUS_OK :
		       STATUS_INVALID_ARGUMENT;
}

static void encoder_session_write(const struct model_image_session *session,
				  unsigned char *bytes)
{
	REQUIRE(session->image_count <=
			(slot_images != NULL ? IMAGE_RESIDENT : 0u) &&
		bytes != NULL);
	image_records++;
}

static const struct model_encoder_operations no_tower = {
	.describe = encoder_describe,
	.create = encoder_create,
	.destroy = encoder_destroy,
	.launches = encoder_launches,
	.image_admitted = encoder_image_admitted,
	.image_prepare = encoder_image_prepare,
	.session_write = encoder_session_write
};

/* The decode lane: the thin program over the lane's areas and the card's second queue, joined to the driver. */
static void open_lane(struct fixture *fixture, uint32_t depth)
{
	struct step_driver *lane = NULL;
	uint32_t kernel = 0;
	REQUIRE(test_host_memory_backend.queue_open(
			fixture->card, BACKEND_QUEUE_LANE,
			&fixture->lane_card) == STATUS_OK);
	REQUIRE(test_host_memory_backend.kernel_prepare(
			fixture->lane_card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
			FILL_RECORD_BYTES, &kernel) == STATUS_OK);
	fixture->lane_record = fixture->cards[0];
	fixture->lane_record.step_offset += LANE_AREAS;
	fixture->lane_record.session_offset += LANE_AREAS;
	fixture->lane_record.result_offset += LANE_AREAS;
	fixture->lane_program = fixture->programs[0];
	fixture->lane_program.cards = &fixture->lane_record;
	const struct execution_program *const program = &fixture->lane_program;
	REQUIRE(step_driver_create(&test_backend, &fixture->lane_card, &program,
				   1u, NULL, &step_numbers, WAIT_NS,
				   &lane) == STATUS_OK);
	/* refused: a lane without a pipeline, no step beside, a driver as its own lane */
	REQUIRE(step_lane_attach(fixture->driver, lane, lane_beside) ==
		STATUS_INVALID_ARGUMENT);
	REQUIRE(step_pipeline_start(lane, depth) == STATUS_OK);
	REQUIRE(step_lane_attach(fixture->driver, lane, 0u) ==
		STATUS_INVALID_ARGUMENT);
	REQUIRE(step_lane_attach(fixture->driver, fixture->driver,
				 lane_beside) == STATUS_INVALID_ARGUMENT);
	REQUIRE(step_lane_of(fixture->driver) == NULL);
	REQUIRE(step_lane_attach(fixture->driver, lane, lane_beside) ==
		STATUS_OK);
	REQUIRE(step_lane_of(fixture->driver) == lane &&
		step_lane_beside(fixture->driver) == lane_beside);
	REQUIRE(step_lane_attach(fixture->driver, lane, lane_beside) ==
		STATUS_INVALID_ARGUMENT);
}

/* form_void_run's: a draft of any confidence is right half the time, so that a round takes two rows a step. */
static void round_policy_made(struct draft_policy_record *policy)
{
	draft_policy_default(policy);
	policy->depth_policy = DRAFT_DEPTH_RATE;
	for (uint32_t mode = 0; mode < DRAFT_SAMPLING_MODES; mode++)
		for (uint32_t position = 0;
		     position < DRAFT_CALIBRATION_POSITIONS; position++)
			for (uint32_t bin = 0; bin < DRAFT_CONFIDENCE_BINS;
			     bin++)
				policy->acceptance[mode][position][bin] =
					DRAFT_PROBABILITY_SCALE >> 1u;
}

static void open_fixture(struct fixture *fixture, bool batch, uint32_t order,
			 uint32_t first, uint32_t cap, uint32_t depth,
			 uint32_t rounds, uint32_t waiters, bool prompt_chunks)
{
	memset(fixture, 0, sizeof(*fixture));
	fixture->long_slot = LONG_SLOT;
	fixture->second_slot = NO_SLOT;
	fixture->held_image = IMAGE_RESIDENT; /* the first window's last */
	fixture->turn_point = POINT_NONE;
	fixture->fewest_chunk_rounds = UINT32_MAX;
	fixture->behind_rows = UINT32_MAX;
	test_host_memory_backend_reset(1, ARENA_BYTES);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	REQUIRE(test_host_memory_backend.card_open(
			0, ARENA_BYTES, &fixture->card) == STATUS_OK);
	uint32_t kernel = 0;
	REQUIRE(test_host_memory_backend.kernel_prepare(
			fixture->card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
			FILL_RECORD_BYTES, &kernel) == STATUS_OK);
	REQUIRE(test_host_memory_backend_set_stand_in(
			KERNEL_FILE_FILL, KERNEL_FILL_WORDS, model_run,
			fixture) == STATUS_OK);
	for (uint32_t view = 0; view < VIEWS; view++)
		fixture->views[view] =
			(struct step_view){ VIEWS_OFFSET + view * VIEW_BYTES,
					    view * THIN_ROWS, THIN_ROWS };
	const struct program_limits limits = {
		.context_token_limit = CONTEXT,
		.row_capacity = chunk_rows,
		.session_capacity = session_count,
		.state_width = STATE_WIDTH_16,
		.cmp_order = sums_order,
		.draft_positions = draft_rounds ? ROUND_DRAFTS : 0
	};
	const uint32_t slice = chunk_rows < SLICE_ROWS ? chunk_rows :
							 SLICE_ROWS,
		       least = STEP_WIDE_LEAST_ROWS,
		       size_count = step_rows != THIN_ROWS ? BATCH_SIZES :
				    ladder_halves	   ? CHUNK_SIZES :
							     LADDER_SIZES,
		       ordinary = 1u + size_count + size_count,
		       program_count =
			       ordinary +
			       (padded_end ? CHUNK_ROWS / SLICE_ROWS : 0u);
	const uint32_t ladder[LADDER_SIZES] = { chunk_rows, slice, least },
		       halves[CHUNK_SIZES] = { chunk_rows, chunk_rows / HALVING,
					       slice, least * HALVING, least };
	static const uint32_t batch_sizes[BATCH_SIZES] = {
		MOST_ROWS,
		BATCH_CAP,
		CHUNK_ROWS,
		TEST_EXACT_TAIL_MOST_ROWS,
		TEST_EXACT_TAIL_LONG_ROWS,
		SLICE_ROWS,
		TEST_EXACT_TAIL_ROWS,
		STEP_WIDE_LEAST_ROWS
	};
	const uint32_t *const sizes = step_rows != THIN_ROWS ? batch_sizes :
				      ladder_halves	     ? halves :
							       ladder;
	static const struct session_range states = { STATE_OFFSET,
						     CONTEXT * sizeof(uint32_t),
						     CONTEXT,
						     sizeof(uint32_t),
						     1,
						     0,
						     0 };
	static const struct window_checkpoint windows = {
		.ring_offset = STATE_OFFSET,
		.checkpoint_offset = WINDOWS_OFFSET,
		.ring_session_stride = CONTEXT * sizeof(uint32_t),
		.ring_rows = CONTEXT,
		.row_bytes = sizeof(uint32_t),
		.window_rows = WINDOW_ROWS
	};
	for (uint32_t index = 0; index < program_count; index++) {
		const enum program_kind kind =
			index == 0 ? batch ? PROGRAM_BATCH : PROGRAM_THIN :
			index <= size_count ? PROGRAM_WIDE :
					      PROGRAM_FULL;
		const uint32_t rows = index == 0 ?
					      step_rows :
					      sizes[(index - 1u) % size_count];
		const uint32_t segments = index == 0 && draft_rounds ?
						  SEGMENTS :
					  index == 0	       ? DRAFT :
					  kind == PROGRAM_WIDE ? 1u :
								 HEAD;
		for (uint32_t segment = 0; segment < segments; segment++) {
			const struct fill_record record = { .value = segment };
			prepare_launch_fill(&fixture->launches[index][segment],
					    kernel, rows, 1, 1, 0, &record,
					    sizeof(record));
			fixture->segments[index][segment] =
				(struct segment_record){
					.first_launch = segment,
					.launch_count = 1,
					.layer = segment >= HEAD ?
							 SEGMENT_NO_LAYER :
							 segment
				};
		}
		fixture->cards[index] = (struct program_card_record){
			.launches = fixture->launches[index],
			.arena_byte_count = ARENA_BYTES,
			.step_offset = STEP_OFFSET,
			.session_offset = SESSION_OFFSET,
			.result_offset = RESULT_OFFSET,
			.logits_offset = PROGRAM_NOWHERE,
			.streams_offset = PROGRAM_NOWHERE,
			.carried_pre_offset = PROGRAM_NOWHERE,
			.engram_rows_offset = PROGRAM_NOWHERE,
			.round_offset = index == 0 && draft_rounds ?
						ROUND_OFFSET :
						PROGRAM_NOWHERE,
			.launch_count = segments,
			.views = rows <= THIN_ROWS ? NULL : fixture->views,
			.view_count = rows <= THIN_ROWS ? 0u : rows / THIN_ROWS
		};
		fixture->programs[index] = (struct execution_program){
			.cards = &fixture->cards[index],
			.segments = fixture->segments[index],
			.limits = limits,
			.card_count = 1,
			.segment_count = segments,
			.row_count = rows,
			.kind = kind,
			.front_segment_count = 1,
			.cone_rows = padded_end ? TEST_CONE_ROWS :
				     chat_cone	? CHAT_CONE_ROWS :
						  1u,
			.padded_full = index >= ordinary,
			.draft_segment_first = index == 0 ? DRAFT : segments,
			.session_ranges = keeps_windows ? &states : NULL,
			.session_range_count = keeps_windows ? 1u : 0u,
			.checkpoints = keeps_windows ? &windows : NULL,
			.checkpoint_count = keeps_windows ? 1u : 0u
		};
		fixture->pointers[index] = &fixture->programs[index];
		for (uint32_t segment = 0; segment < segments; segment++) {
			const struct fill_record record = {
				.word_count = BESIDE_WORDS, .value = segment
			};
			prepare_launch_fill(
				&fixture->beside_launches[index][segment],
				kernel, rows, 1, 1, 0, &record, sizeof(record));
		}
		fixture->beside_cards[index] = fixture->cards[index];
		fixture->beside_cards[index].launches =
			fixture->beside_launches[index];
		fixture->beside[index] = fixture->programs[index];
		fixture->beside[index].cards = &fixture->beside_cards[index];
		fixture->beside_pointers[index] =
			index == 0 ? NULL : &fixture->beside[index];
	}
	REQUIRE(step_driver_create(&test_backend, &fixture->card,
				   fixture->pointers, program_count, NULL,
				   &step_numbers, WAIT_NS,
				   &fixture->driver) == STATUS_OK);
	if (takes_images) {
		for (uint32_t index = ordinary; index < program_count; index++)
			fixture->pointers[index] = NULL;
		const struct model_plan *const plan =
			(const struct model_plan *)fixture;
		REQUIRE((images_queued ?
				 step_images_attach_queued(
					 fixture->driver, &no_tower, plan,
					 ARITHMETIC_CLASS_SM_80) :
				 step_images_attach(fixture->driver, &no_tower,
						    plan,
						    ARITHMETIC_CLASS_SM_80)) ==
				STATUS_OK &&
			step_images_queued(fixture->driver) == images_queued &&
			step_image_programs_attach(fixture->driver,
						   fixture->pointers,
						   program_count) == STATUS_OK);
		if (images_queued)
			test_host_memory_backend_set_polls_before_a_mark_passes(
				IMAGE_QUEUE, image_looks);
	}
	if (second_forms)
		REQUIRE(step_beside_programs_attach(
				fixture->driver, fixture->beside_pointers,
				takes_images ? fixture->beside_pointers : NULL,
				program_count) == STATUS_OK);
	if (depth > 1u)
		REQUIRE(step_pipeline_start(fixture->driver, depth) ==
			STATUS_OK);
	if (lane_beside != 0 && depth > 1u) /* a lane needs a pipeline */
		open_lane(fixture, depth);
	struct draft_policy_record round_policy; /* the engine copies it */
	round_policy_made(&round_policy);
	fixture->description = (struct engine_description_record){
		.session_slot_count = session_count,
		.context_token_limit = CONTEXT,
		.vocabulary_size = VOCABULARY,
		.end_token_id = END_TOKEN,
		.front_steps = 1,
		.wide_rows = chunk_rows,
		.chunks_in_flight = 1,
		.prefill_margin = PREFILL_MARGIN,
		.prefill_first = first,
		.prefill_prompt_chunks = prompt_chunks ? 1u : 0u,
		.prefill_order = order,
		.prefill_decode_rows = cap,
		.prefill_decode_rounds = rounds,
		.prefill_decode_waiters = waiters,
		.prefill_decode_share = decode_share != 0 ? decode_share :
							    lane_share,
		.prefix_thin_qualified = 1,
		.prefill_chat_turns = chat_turns ? 1u : 0u,
		.prefill_lead_chunks = lead_chunks,
		.prefill_shared_chunks = shared_chunks ? 1u : 0u,
		.prefill_mixed_chunks = mixed_chunks,
		.prefill_join_tail = padded_end ? PREFILL_JOIN_PADDED : 0u,
		.prefill_cone_skip = padded_end || mixed_chunks ||
						     step_rows != THIN_ROWS ?
					     1u :
					     0u,
		.prefill_tail_rows =
			step_rows != THIN_ROWS ? TEST_EXACT_TAIL_MOST_ROWS : 0u,
		.speculative_depth = draft_rounds ? ROUND_DRAFTS : 0u,
		.draft_policy = draft_rounds ? &round_policy : NULL,
		.draft_round_steps = draft_rounds ? ROUND_STEPS : 0u
	};
	REQUIRE(engine_create(fixture->driver, &fixture->description,
			      &test_engine_model_numbers, step_rows,
			      &fixture->engine) == STATUS_OK);
}

static void close_fixture(struct fixture *fixture)
{
	engine_destroy(fixture->engine);
	step_driver_destroy(fixture->driver); /* with its lane */
	if (fixture->lane_card != NULL)
		test_host_memory_backend.card_close(fixture->lane_card,
						    WAIT_NS);
	test_host_memory_backend.card_close(fixture->card, WAIT_NS);
}

static void submit_rows(struct fixture *fixture, uint32_t slot,
			const uint32_t *tokens, uint32_t kept, uint32_t count,
			uint32_t limit)
{
	const struct generation_command_record command = {
		.new_token_ids = tokens + kept,
		.session_slot = slot,
		.kept_token_count = kept,
		.new_token_count = count - kept,
		.generated_token_limit = limit,
		.sampler_top_p = 1.0f,
		.request_tag = slot + 1u,
		.images = slot == IMAGE_SLOT ? slot_images : NULL
	};
	REQUIRE(engine_submit(fixture->engine, &command) == STATUS_OK);
}

static void submit(struct fixture *fixture, uint32_t slot)
{
	const bool reads_long = prompt_lengths != NULL ||
				is_long(fixture, slot);
	submit_rows(fixture, slot, prompt, 0,
		    prompt_lengths != NULL ? prompt_lengths[slot] :
		    reads_long		   ? LONG_PROMPT :
					     SHORT_PROMPT,
		    reads_long ? LONG_LIMIT : SHORT_LIMIT);
}

/* With a pipeline the launch of a step holds the card's thread, and the engine's may still take off a step beside it.
 * Waits until the held step is the oldest in flight and as many fly as can, one an owner: the engine's thread, which
 * counts them and looks for commands under one hold of its lock, then finds what is submitted at its next landing. */
static void pipeline_held(struct fixture *fixture, uint32_t owners)
{
	const struct timespec pause = { 0, DELAY_NS };
	const uint32_t flights = owners < PIPELINE_DEPTH ? owners :
							   PIPELINE_DEPTH;
	struct engine_stats stats = { 0 };
	atomic_store(&fixture->is_held, true);
	while (!atomic_load(&fixture->is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	REQUIRE(engine_stats_tables(&stats, session_count) == STATUS_OK);
	bool is_full = false;
	for (uint32_t poll = 0; poll < FOLLOWER_POLLS && !is_full; poll++) {
		REQUIRE(nanosleep(&pause, NULL) == 0 &&
			engine_stats_counters(fixture->engine, &stats) ==
				STATUS_OK);
		is_full = stats.flights == flights &&
			  stats.steps_landed + 1u ==
				  atomic_load(&fixture->held_step);
	}
	engine_stats_tables_free(&stats);
	REQUIRE(is_full);
}

/* Submits the prompts at slots while the engine's thread is held in the launch of a step (a decoder's, or that of a
 * prompt submitted with is_held set; with a pipeline behind pipeline_held): it finds all of them at its next look,
 * however long this thread pauses between two. */
static void submit_together(struct fixture *fixture, const uint32_t *slots,
			    uint32_t count)
{
	const struct timespec pause = { 0, DELAY_NS };
	atomic_store(&fixture->is_held, true);
	while (!atomic_load(&fixture->is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	for (uint32_t index = 0; index < count; index++)
		submit(fixture, slots[index]);
	atomic_store(&fixture->is_held, false);
}

/* Whether an event came within wait_ms; it goes to its trace, *is_final_out says whether it is a final one. */
static bool taken_within(struct fixture *fixture, struct trace traces[SESSIONS],
			 int wait_ms, bool *is_final_out)
{
	int descriptor = -1;
	REQUIRE(engine_event_descriptor(fixture->engine, &descriptor) ==
		STATUS_OK);
	for (;;) {
		struct pollfd poll_event = { descriptor, POLLIN, 0 };
		const int ready = poll(&poll_event, 1, wait_ms);
		REQUIRE(ready >= 0);
		if (ready == 0)
			return false;
		struct generation_event event;
		bool available = false;
		REQUIRE(engine_next_event(fixture->engine, &event,
					  &available) == STATUS_OK);
		if (!available)
			continue;
		REQUIRE(event.request_tag >= 1u &&
			event.request_tag <= session_count &&
			(event.status == STATUS_OK || takes_failures));
		struct trace *const trace = &traces[event.request_tag - 1u];
		REQUIRE(trace->count < EVENTS);
		trace->events[trace->count++] = event;
		*is_final_out = event.event_kind != GENERATION_EVENT_TOKEN;
		return true;
	}
}

static bool take(struct fixture *fixture, struct trace traces[SESSIONS])
{
	bool is_final = false;
	REQUIRE(taken_within(fixture, traces, WAIT_MS, &is_final));
	return is_final;
}

static bool same_events(const struct trace *own, const struct trace *other)
{
	return own->count == other->count &&
	       memcmp(own->events, other->events,
		      own->count * sizeof(own->events[0])) == 0;
}

/* A trace without events has none but tokens yet. */
static uint32_t last_kind(const struct trace *trace)
{
	return trace->count == 0 ? (uint32_t)GENERATION_EVENT_TOKEN :
				   trace->events[trace->count - 1u].event_kind;
}

/* Whether a mixed run needs --prefill_prompt_chunks=1 to keep solo bits: a decoder's turn without reserved prefill
 * (no prefill_order head, no prefill_first) takes the rows of every ready owner, a prompt's chunk rows too; a decode
 * cap only gives the decoders rounds between chunks. */
static bool prompt_chunks_needed(uint32_t order, uint32_t first)
{
	return order == 0 && first == 0;
}

/* Whether every owner's token and logit events equal its solo run's. */
static bool mixed_run(const struct trace solo[SESSIONS], bool batch,
		      uint32_t depth, uint32_t order, uint32_t first,
		      uint32_t cap, uint32_t rounds, uint32_t short_owners,
		      uint32_t waiters, bool prompt_chunks)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, batch, order, first, cap, depth, rounds, waiters,
		     prompt_chunks);
	/* on share_runs' clock the decoder may be far ahead of this thread: the card holds it until every prompt is in,
	 * so that it has the same tokens left to draw beside them in every run */
	fixture.holding_draw = engine_is_timed ? WARM_TOKENS : 0u;
	submit(&fixture, 0);
	const struct timespec pause = { 0, DELAY_NS };
	while (engine_is_timed && !atomic_load(&fixture.is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	while (!engine_is_timed && traces[0].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	for (uint32_t slot = 1; slot < short_owners; slot++)
		submit(&fixture, slot);
	submit(&fixture, LONG_SLOT);
	atomic_store(&fixture.is_held, false);
	uint32_t finals = 0;
	while (finals < short_owners + 1u)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	bool same = true;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		if (slot < short_owners || slot == LONG_SLOT)
			same = same && solo[slot].count == traces[slot].count &&
			       memcmp(solo[slot].events, traces[slot].events,
				      solo[slot].count *
					      sizeof(solo[slot].events[0])) ==
				       0;
	printf("%s depth=%u order=%u first=%u cap=%u rounds=%u shorts=%u"
	       " waiters=%u prompt_chunks=%u largest=%u consecutive=%u"
	       " min_rounds=%u: %s\n",
	       batch ? "BATCH" : "THIN", depth, order, first, cap, rounds,
	       short_owners, waiters, prompt_chunks ? 1u : 0u,
	       fixture.largest_chunk, fixture.most_chunks,
	       fixture.fewest_chunk_rounds,
	       same ? "solo bits" : "parts from solo");
	if (cap != 0) {
		REQUIRE((fixture.largest_chunk == SLICE_ROWS ||
			 (waiters != 0 &&
			  fixture.largest_chunk == CHUNK_ROWS)) &&
			fixture.most_chunks == 1u);
		if (engine_is_timed && depth == 1u)
			REQUIRE(fixture.during_prefill[0] >=
				SHARE_ROUNDS_LEAST * LONG_PROMPT / SLICE_ROWS);
		if (short_owners == 1u)
			REQUIRE(fixture.fewest_chunk_rounds != UINT32_MAX &&
				fixture.fewest_chunk_rounds >= rounds);
		for (uint32_t slot = 0; slot < short_owners; slot++) {
			printf("short%u during prefill=%u max_chunk_gap=%u\n",
			       slot, fixture.during_prefill[slot],
			       fixture.most_waiting_chunks[slot]);
			REQUIRE(fixture.during_prefill[slot] != 0 &&
				fixture.most_waiting_chunks[slot] <=
					SHORT_OWNERS + PIPELINE_DEPTH);
		}
	} else {
		/* The old ordered THIN path can starve the prompt until decode finishes. */
		REQUIRE(fixture.largest_chunk == 0 ||
			fixture.largest_chunk == CHUNK_ROWS);
		if (first != 0)
			REQUIRE(fixture.most_chunks > 1u);
	}
	return same;
}

/* step_beside_programs_attach: a decoder that begins and ends within one prompt, and the same two without second
 * forms. The prompt's chunks take the first form, the second while the decoder runs (one beside one: at a tie the chunk
 * yields), the first again; both prompts have the bits of the first form alone. The decoder comes while a chunk waits
 * for it. A decode lane, whose steps another thread runs, takes one step beside each of the prompt's, so the chunks
 * pass one at a time until the decoder has ended, whatever the machine runs beside this test. */
static void form_changes_run(uint32_t depth, bool has_lane)
{
	static struct trace plain[SESSIONS], traces[SESSIONS];
	const struct timespec pause = { 0, DELAY_NS };
	for (uint32_t run = 0; run < SWITCH_VALUES; run++) {
		struct fixture fixture;
		second_forms = run != 0;
		lane_beside = has_lane ? 1u : 0u;
		memset(traces, 0, sizeof(traces));
		open_fixture(&fixture, false, 0, 0, SLICE_ROWS, depth, 1u, 0,
			     true);
		lane_beside = 0;
		atomic_store(&fixture.steps_let, FORMS_STEPS);
		atomic_store(&fixture.holds_chunks, true);
		submit(&fixture, LONG_SLOT);
		while (!atomic_load(&fixture.has_chunk_waited))
			REQUIRE(nanosleep(&pause, NULL) == 0);
		submit_rows(&fixture, 0, prompt, 0, SHORT_PROMPT, FORMS_LIMIT);
		for (uint32_t passed = FORMS_STEPS;
		     has_lane &&
		     last_kind(&traces[0]) == GENERATION_EVENT_TOKEN;) {
			bool is_final = false;
			if (!taken_within(&fixture, traces, FORMS_WAIT_MS,
					  &is_final))
				atomic_store(&fixture.steps_let, ++passed);
		}
		atomic_store(&fixture.holds_chunks, false);
		for (uint32_t finals = has_lane ? 1u : 0u;
		     finals < ENDING_PROMPTS;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		if (run == 0)
			memcpy(plain, traces, sizeof(plain));
		printf("forms depth=%u lane=%u: %u chunks in the first, %u in the second, %u changes\n",
		       depth, has_lane ? 1u : 0u, fixture.form_chunks[0],
		       fixture.form_chunks[1], fixture.form_changes);
		REQUIRE(same_events(&plain[0], &traces[0]) &&
			same_events(&plain[LONG_SLOT], &traces[LONG_SLOT]));
		REQUIRE(second_forms ?
				fixture.form_chunks[0] > FORMS_STEPS &&
					fixture.form_chunks[1] != 0 &&
					fixture.form_changes == FORMS_CHANGES &&
					!fixture.last_beside :
				fixture.form_chunks[1] == 0);
	}
	second_forms = true;
}

/* chunk_yields: three decoders beside one prompt and two beside two, whose chunks all take the second form; then one
 * decoder beside two prompts, whose chunks take the first form until the shorter is read, and the second from there on,
 * the sides being equal. The chunks take rows of both prompts, so that the shorter's end waits for no chunk of the
 * other. Each session has the bits of the same run without second forms. */
static void form_sides_run(uint32_t depth)
{
	static const uint32_t slots[] = { LONG_SLOT, LONG_SLOT - 1u };
	static const uint32_t lengths[SESSIONS] = {
		[LONG_SLOT - 1u] = LONG_PROMPT / 2u, [LONG_SLOT] = LONG_PROMPT
	};
	static const uint32_t sides[FORMS_SIDES][SWITCH_VALUES] = {
		{ 3u, 1u }, { 2u, 2u }, { 1u, 2u }
	}; /* decoders, prompts */
	static struct trace plain[SESSIONS], traces[SESSIONS];
	one_form = shared_chunks = true;
	mixed_chunks = 1u;
	for (uint32_t run = 0; run < FORMS_SIDES * SWITCH_VALUES; run++) {
		const uint32_t decoders = sides[run / SWITCH_VALUES][0],
			       prompts = sides[run / SWITCH_VALUES][1];
		struct fixture fixture;
		second_forms = run % SWITCH_VALUES != 0;
		memset(traces, 0, sizeof(traces));
		open_fixture(&fixture, false, 0, 0, 0, depth, 1u, 0, true);
		for (uint32_t slot = 0; slot < decoders; slot++)
			submit(&fixture, slot);
		for (uint32_t slot = 0; slot < decoders; slot++)
			while (traces[slot].count == 0)
				REQUIRE(!take(&fixture, traces));
		if (depth > 1u)
			pipeline_held(&fixture, decoders);
		prompt_lengths = lengths;
		submit_together(&fixture, slots, prompts);
		prompt_lengths = NULL;
		for (uint32_t finals = 0; finals < decoders + prompts;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		printf("sides depth=%u, %u decoders, %u prompts: %u chunks in the first form,"
		       " %u in the second, %u changes\n",
		       depth, decoders, prompts, fixture.form_chunks[0],
		       fixture.form_chunks[1], fixture.form_changes);
		if (!second_forms) {
			memcpy(plain, traces, sizeof(plain));
			REQUIRE(fixture.form_chunks[1] == 0);
			continue;
		}
		for (uint32_t slot = 0; slot < SESSIONS; slot++)
			REQUIRE(same_events(&plain[slot], &traces[slot]));
		REQUIRE(fixture.last_beside && fixture.form_chunks[1] != 0 &&
			(fixture.form_chunks[0] != 0) == (prompts > decoders) &&
			fixture.form_changes == (prompts > decoders ? 1u : 0u));
	}
	one_form = shared_chunks = false;
	mixed_chunks = 0u;
	second_forms = true;
}

/* chunk_yields: a decoder whose end token has landed decodes no more, though a void step of its last round is still in
 * flight (final_kind): the chunks of a prompt that came meanwhile take the first form. */
static void form_void_run(void)
{
	static struct trace traces[SESSIONS];
	const struct timespec pause = { 0, DELAY_NS };
	struct fixture fixture;
	memset(traces, 0, sizeof(traces));
	draft_rounds = true;
	end_position = (int32_t)ROUND_END_ROW;
	open_fixture(&fixture, false, 0, 0, SLICE_ROWS, PIPELINE_DEPTH, 1u, 0,
		     true);
	atomic_store(&fixture.awaits_stop, true);
	submit(&fixture, 0);
	while (!atomic_load(&fixture.is_ending))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	submit(&fixture, LONG_SLOT);
	atomic_store(&fixture.awaits_stop, false);
	for (uint32_t finals = 0; finals < ENDING_PROMPTS;)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	draft_rounds = false;
	end_position = -1;
	printf("a void step: %u chunks in the first form, %u in the second\n",
	       fixture.form_chunks[0], fixture.form_chunks[1]);
	REQUIRE(last_kind(&traces[0]) ==
			GENERATION_EVENT_FINISHED_AT_END_TOKEN &&
		fixture.form_chunks[0] != 0 && fixture.form_chunks[1] == 0);
}

/* prefill_prompt_chunks: only the decoders and the prompt are ready. Landing a prompt flight must not consume an
 * emitting decoder's next turn, and a decoders' step that passes over the chunk-ready prompt leaves it the next turn,
 * wherever its slot lies among theirs: each decoder draws once between two chunks. One decoder in both slot orders
 * (the warm arrival shifted by one token exercises both round-robin phases), and decoders on both sides of the
 * prompt's slot, which a walk from any decoder wraps over. The same with a prefill_order (its prompt head's turn)
 * without prefill_first and prefill_decode_rows. */
static void guarded_decoder_run(bool batch, uint32_t order, uint32_t long_slot,
				const uint32_t *decoders,
				uint32_t decoder_count, uint32_t warm_tokens)
{
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	for (uint32_t owner = 0; owner <= decoder_count; owner++) {
		open_fixture(&fixture, batch, 0, 0, 0, 1, 1, 0, false);
		fixture.long_slot = long_slot;
		submit(&fixture,
		       owner < decoder_count ? decoders[owner] : long_slot);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, batch, order, 0, 0, 1, 1, 0,
		     prompt_chunks_needed(order, 0));
	fixture.long_slot = long_slot;
	for (uint32_t owner = 0; owner < decoder_count; owner++) {
		submit(&fixture, decoders[owner]);
		while (traces[decoders[owner]].count < warm_tokens)
			REQUIRE(!take(&fixture, traces));
	}
	submit(&fixture, long_slot);
	uint32_t finals = 0;
	while (finals < decoder_count + 1u)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	for (uint32_t owner = 0; owner <= decoder_count; owner++) {
		const uint32_t slot = owner < decoder_count ? decoders[owner] :
							      long_slot;
		REQUIRE(solo[slot].count == traces[slot].count &&
			memcmp(solo[slot].events, traces[slot].events,
			       solo[slot].count *
				       sizeof(solo[slot].events[0])) == 0);
	}
	REQUIRE(fixture.long_started && fixture.long_drawn &&
		fixture.had_chunk);
	REQUIRE(fixture.largest_chunk == CHUNK_ROWS);
	REQUIRE(fixture.most_chunks == 1u &&
		fixture.fewest_chunk_rounds != UINT32_MAX &&
		fixture.fewest_chunk_rounds >= 1u);
	for (uint32_t owner = 0; owner < decoder_count; owner++) {
		const uint32_t slot = decoders[owner];
		printf("guarded %s first0/order%u/cap0 depth1 decoder%u of %u prompt%u"
		       " warm%u during=%u chunk_gap=%u min_rounds=%u\n",
		       batch ? "BATCH" : "THIN", order, slot, decoder_count,
		       long_slot, warm_tokens, fixture.during_prefill[slot],
		       fixture.most_waiting_chunks[slot],
		       fixture.fewest_chunk_rounds);
		REQUIRE(fixture.during_prefill[slot] != 0);
		REQUIRE(fixture.most_waiting_chunks[slot] == 1u);
	}
}

/* Two equal prompts submitted together beside a decoder (slot 0), one in the slot right after the decoder's: they
 * take chunks in turn, so when one draws its first token the other has at most BEHIND_ROWS_MOST rows still to run
 * (owner, 4 Nov 2026: concurrent prefills are never serialised), on every path, and where the run keeps solo bits
 * (prompt_chunks_needed) each keeps its solo token and logit events. With a decode cap and no prompt head (order
 * 0) a decode round once moved the round's cursor to the slot after the decoder's, so that prompt took every chunk
 * and the other waited for its whole prompt. */
static void concurrent_prompts_run(uint32_t depth, uint32_t order, uint32_t cap,
				   bool prompt_chunks)
{
	const uint32_t slots[] = { 0u, SECOND_LONG_SLOT, LONG_SLOT };
	const uint32_t slot_count = sizeof(slots) / sizeof(slots[0]);
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	for (uint32_t owner = 0; owner < slot_count; owner++) {
		open_fixture(&fixture, false, 0, 0, 0, 1, 1, 0, false);
		fixture.second_slot = SECOND_LONG_SLOT;
		submit(&fixture, slots[owner]);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, false, order, 0, cap, depth, 1u, 0,
		     prompt_chunks);
	fixture.second_slot = SECOND_LONG_SLOT;
	submit(&fixture, 0);
	while (traces[0].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	submit_together(&fixture, slots + 1, slot_count - 1u);
	uint32_t finals = 0;
	while (finals < slot_count)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	for (uint32_t owner = 0;
	     owner < slot_count &&
	     (prompt_chunks || !prompt_chunks_needed(order, 0));
	     owner++) {
		const uint32_t slot = slots[owner];
		REQUIRE(solo[slot].count == traces[slot].count &&
			memcmp(solo[slot].events, traces[slot].events,
			       solo[slot].count *
				       sizeof(solo[slot].events[0])) == 0);
	}
	const uint32_t first = fixture.drawn_steps[SECOND_LONG_SLOT],
		       second = fixture.drawn_steps[LONG_SLOT];
	printf("concurrent prompts depth=%u order=%u cap=%u prompt_chunks=%u"
	       " drawn at steps %u/%u of %u, the other's rows behind %u\n",
	       depth, order, cap, prompt_chunks ? 1u : 0u, first, second,
	       fixture.front_steps, fixture.behind_rows);
	REQUIRE(first != 0 && second != 0 &&
		fixture.behind_rows <= BEHIND_ROWS_MOST);
}

/* --prefill_mixed_chunks=2 (PREFILL_MIXED_TURNS): one long prompt and three of small tokens, submitted together in
 * chunks of wide rows, with 1 and with 2; every prompt keeps its solo events. With a lead (small holds three chunks or
 * more and is less than a quarter of the long one) the first of the three draws sooner and nobody later; without one
 * (too few chunks, or more than a quarter, however few of them are left) every prompt draws at the same step as with
 * 1. */
#define TURNS_NARROW_ROWS 320u
#define TURNS_LEAD_TOKENS 1024u /* three chunks of TURNS_NARROW_ROWS and more */
#define TURNS_LIKE_TOKENS 1600u /* more than a quarter of LONG_PROMPT */
#define TURNS_FEW_TOKENS 1184u /* fewer than three of CHUNK_ROWS */
static void mixed_turns_run(uint32_t wide, uint32_t small, bool lead)
{
	const uint32_t slots[] = { LONG_SLOT, 0u, SECOND_LONG_SLOT,
				   FILL_SLOT + 1u };
	const uint32_t lengths[] = { LONG_PROMPT, small, small, small };
	const uint32_t count = sizeof(slots) / sizeof(slots[0]);
	struct trace solo[SESSIONS] = { 0 };
	uint32_t first[SESSIONS] = { 0 };
	chunk_rows = wide;
	one_form = shared_chunks = true;
	for (uint32_t run = 0; run < count + SWITCH_VALUES; run++) {
		struct fixture f;
		struct trace group[SESSIONS] = { 0 };
		const bool alone = run < count;
		mixed_chunks = alone ? 1u : run - count + 1u;
		open_fixture(&f, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
		if (alone)
			submit_rows(&f, slots[run], prompt, 0, lengths[run],
				    KEPT_LIMIT);
		else {
			atomic_store(&f.is_held, true);
			submit_rows(&f, FILL_SLOT, prompt, 0, SHORT_PROMPT, 1u);
			pipeline_held(&f, 1u);
			for (uint32_t i = 0; i < count; i++)
				submit_rows(&f, slots[i], prompt, 0, lengths[i],
					    KEPT_LIMIT);
			atomic_store(&f.is_held, false);
		}
		for (uint32_t remaining = alone ? 1u : count + 1u; remaining;) {
			if (take(&f, alone ? solo : group))
				remaining--;
		}
		close_fixture(&f);
		if (alone)
			continue;
		for (uint32_t i = 0; i < count; i++) {
			const uint32_t slot = slots[i];
			const uint32_t draw = f.first_draws[slot];
			REQUIRE(draw != 0 &&
				same_events(&solo[slot], &group[slot]));
			if (mixed_chunks == 1u)
				first[slot] = draw;
			else if (lead)
				REQUIRE(draw <= first[slot]);
			else
				REQUIRE(draw == first[slot]);
		}
		if (lead && mixed_chunks == PREFILL_MIXED_TURNS)
			REQUIRE(f.first_draws[FILL_SLOT + 1u] <
				first[FILL_SLOT + 1u]);
		printf("mixed turns %u width %u first draws %u/%u/%u/%u\n",
		       mixed_chunks, wide, f.first_draws[0],
		       f.first_draws[SECOND_LONG_SLOT],
		       f.first_draws[FILL_SLOT + 1u], f.first_draws[LONG_SLOT]);
	}
	one_form = shared_chunks = false;
	mixed_chunks = 0;
	chunk_rows = CHUNK_ROWS;
}

/* --prefill_chat_turns: CHATS prompts released together behind a short one that holds the pipeline, each by itself and
 * then all with 0 and with 1: every one its own events. Chats that go on by unlike numbers of rows: with 1 the last
 * one, the shortest, draws in an earlier step. Chats alike, or one of them without a prefix or with more new rows than
 * two wide chunks: every first token in the step it has with 0. */
static const struct chat_case {
	const char *title;
	uint32_t kept[CHATS], rows[CHATS];
	bool is_reordered;
} chat_cases[] = { { "unlike",
		     { CHAT_KEPT, CHAT_KEPT, CHAT_KEPT, CHAT_KEPT },
		     { CHAT_LONG_ROWS, CHAT_LONG_ROWS - LEAST_CHUNK_ROWS,
		       CHAT_ROWS + LEAST_CHUNK_ROWS, CHAT_ROWS / HALVING },
		     true },
		   { "alike",
		     { CHAT_KEPT, CHAT_KEPT, CHAT_KEPT, CHAT_KEPT },
		     { CHAT_ROWS, CHAT_ROWS, CHAT_ROWS, CHAT_ROWS },
		     false },
		   { "one without a prefix",
		     { 0u, CHAT_KEPT, CHAT_KEPT, CHAT_KEPT },
		     { CHAT_LONG_ROWS, CHAT_LONG_ROWS, CHAT_ROWS,
		       CHAT_ROWS / HALVING },
		     false },
		   { "one longer",
		     { CHAT_KEPT, CHAT_KEPT, CHAT_KEPT, CHAT_KEPT },
		     { CHAT_ROWS + CHAT_ROWS + LEAST_CHUNK_ROWS, CHAT_LONG_ROWS,
		       CHAT_ROWS, CHAT_ROWS / HALVING },
		     false } };

static void chat_case_run(const struct chat_case *chats)
{
	static const uint32_t slots[CHATS] = { FILL_SLOT + 1u, LONG_SLOT, 0u,
					       SECOND_LONG_SLOT };
	static struct trace solo[SESSIONS], traces[SESSIONS];
	uint32_t draws[SWITCH_VALUES][CHATS] = { { 0 } };
	memset(solo, 0, sizeof(solo));
	for (uint32_t run = 0; run < CHATS + SWITCH_VALUES; run++) {
		struct fixture fixture;
		const bool alone = run < CHATS;
		const uint32_t value = alone ? 0u : run - CHATS;
		chat_turns = value != 0;
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		for (uint32_t chat = 0; chat < CHATS; chat++) {
			memset(traces, 0, sizeof(traces));
			if ((alone && chat != run) || chats->kept[chat] == 0)
				continue;
			submit_rows(&fixture, slots[chat], prompt, 0,
				    chats->kept[chat], 1u);
			while (!take(&fixture, traces))
				;
		}
		memset(traces, 0, sizeof(traces));
		memset(fixture.first_draws, 0, sizeof(fixture.first_draws));
		if (!alone) {
			atomic_store(&fixture.is_held, true);
			submit_rows(&fixture, FILL_SLOT, prompt, 0,
				    SHORT_PROMPT, 1u);
			pipeline_held(&fixture, 1u);
		}
		for (uint32_t chat = 0; chat < CHATS; chat++)
			if (!alone || chat == run)
				submit_rows(&fixture, slots[chat], prompt,
					    chats->kept[chat],
					    chats->kept[chat] +
						    chats->rows[chat],
					    KEPT_LIMIT);
		atomic_store(&fixture.is_held, false);
		for (uint32_t finals = 0; finals < (alone ? 1u : CHATS + 1u);)
			finals += take(&fixture, alone ? solo : traces) ? 1u :
									  0u;
		close_fixture(&fixture);
		if (alone)
			continue;
		printf("--prefill_chat_turns=%u, chats %s: first tokens in steps",
		       value, chats->title);
		for (uint32_t chat = 0; chat < CHATS; chat++) {
			draws[value][chat] = fixture.first_draws[slots[chat]];
			printf(" %u", draws[value][chat]);
			REQUIRE(draws[value][chat] != 0 &&
				same_events(&solo[slots[chat]],
					    &traces[slots[chat]]));
		}
		printf("\n");
	}
	if (chats->is_reordered)
		REQUIRE(draws[1][CHATS - 1u] < draws[0][CHATS - 1u]);
	else
		REQUIRE(memcmp(draws[0], draws[1], sizeof(draws[0])) == 0);
}

static void chat_turns_run(void)
{
	chunk_rows = CHAT_ROWS;
	mixed_chunks = one_form = ladder_halves = shared_chunks = chat_cone =
		true;
	lead_chunks = 1u;
	for (size_t at = 0; at < sizeof(chat_cases) / sizeof(chat_cases[0]);
	     at++)
		chat_case_run(&chat_cases[at]);
	mixed_chunks = one_form = ladder_halves = shared_chunks = chat_cone =
		chat_turns = false;
	chunk_rows = CHUNK_ROWS;
}

/* --prefill_lead_chunks: two long prompts submitted together at PIPELINE_DEPTH, in turns (1) and with LEAD_CHUNKS:
 * both keep their solo bits; with the lead the first prompt draws at least LEAD_GAIN_STEPS steps sooner and the other
 * at most LEAD_SLACK_STEPS later (the lead's last steps run beside the other's chunks: nobody waits for a whole
 * prompt). */
static void lead_prompts_run(void)
{
	const uint32_t slots[] = { SECOND_LONG_SLOT, LONG_SLOT };
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	for (uint32_t owner = 0; owner < SWITCH_VALUES; owner++) {
		open_fixture(&fixture, false, 0, 0, 0, 1, 1, 0, false);
		fixture.second_slot = SECOND_LONG_SLOT;
		submit(&fixture, slots[owner]);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	uint32_t first[SWITCH_VALUES], second[SWITCH_VALUES];
	for (uint32_t led = 0; led < SWITCH_VALUES; led++) {
		struct trace traces[SESSIONS] = { 0 };
		lead_chunks = led != 0 ? LEAD_CHUNKS : 1u;
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		lead_chunks = 0;
		fixture.second_slot = SECOND_LONG_SLOT;
		atomic_store(&fixture.is_held, true);
		submit_rows(&fixture, FILL_SLOT, prompt, 0, SHORT_PROMPT, 1u);
		pipeline_held(&fixture, 1u);
		submit_together(&fixture, slots, SWITCH_VALUES);
		uint32_t finals = 0;
		while (finals < SWITCH_VALUES + 1u)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		for (uint32_t owner = 0; owner < SWITCH_VALUES; owner++) {
			const uint32_t slot = slots[owner];
			REQUIRE(solo[slot].count == traces[slot].count &&
				memcmp(solo[slot].events, traces[slot].events,
				       solo[slot].count *
					       sizeof(solo[slot].events[0])) ==
					0);
		}
		const uint32_t one = fixture.drawn_steps[SECOND_LONG_SLOT],
			       other = fixture.drawn_steps[LONG_SLOT];
		first[led] = one < other ? one : other;
		second[led] = one < other ? other : one;
		printf("lead prompts lead_chunks=%u: drawn at steps %u/%u of %u\n",
		       led != 0 ? LEAD_CHUNKS : 1u, first[led], second[led],
		       fixture.front_steps);
	}
	REQUIRE(first[0] != 0 && first[1] != 0 &&
		first[1] + LEAD_GAIN_STEPS <= first[0] &&
		second[1] <= second[0] + LEAD_SLACK_STEPS);
}

/* --prefill_shared_chunks: prompts of five lengths, below the least chunk to several of the largest, submitted while
 * the card waits: each with its solo bits, in chunks of several prompts' whole granules, in fewer steps than with
 * chunks of their own; and a prompt alone the same bits too. With --prefill_ladder_halves' programs of 512 and 128
 * rows between those of 1,024, 256 and 64 the same, in fewer steps again. */
static void shared_chunks_run(void)
{
	static const uint32_t lengths[SESSIONS] = { 499u, 61u, 1000u, 2101u,
						    LONG_PROMPT };
	struct fixture fixture;
	static struct trace solo[SHARE_FORMS][SESSIONS];
	memset(solo, 0, sizeof(solo));
	one_form = true;
	prompt_lengths = lengths;
	chunk_rows = CROWD_ROWS;
	for (uint32_t shares = 0; shares < SHARE_FORMS; shares++)
		for (uint32_t slot = 0; slot < SESSIONS; slot++) {
			shared_chunks = shares != 0;
			ladder_halves = shares + 1u == SHARE_FORMS;
			open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH,
				     1u, 0, true);
			submit(&fixture, slot);
			while (!take(&fixture, solo[shares])) {
			}
			close_fixture(&fixture);
			REQUIRE(solo[0][slot].count ==
					solo[shares][slot].count &&
				memcmp(solo[0][slot].events,
				       solo[shares][slot].events,
				       solo[0][slot].count *
					       sizeof(solo[0][slot].events[0])) ==
					0);
		}
	uint32_t steps[SHARE_FORMS];
	for (uint32_t shares = 0; shares < SHARE_FORMS; shares++) {
		struct trace traces[SESSIONS] = { 0 };
		shared_chunks = shares != 0;
		ladder_halves = shares + 1u == SHARE_FORMS;
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		atomic_store(&fixture.is_held, true);
		for (uint32_t slot = 0; slot < SESSIONS; slot++)
			submit(&fixture, slot);
		atomic_store(&fixture.is_held, false);
		uint32_t finals = 0;
		while (finals < SESSIONS)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		for (uint32_t slot = 0; slot < SESSIONS; slot++)
			REQUIRE(solo[0][slot].count == traces[slot].count &&
				memcmp(solo[0][slot].events,
				       traces[slot].events,
				       solo[0][slot].count *
					       sizeof(solo[0][slot].events[0])) ==
					0);
		steps[shares] = fixture.front_steps;
		printf("shared chunks=%u, halves=%u: %u steps, %u chunks of several prompts\n",
		       shared_chunks ? 1u : 0u, ladder_halves ? 1u : 0u,
		       fixture.front_steps, fixture.shared_steps);
		REQUIRE((fixture.shared_steps != 0) == (shares != 0));
	}
	REQUIRE(steps[1] + SHARED_FEWER_STEPS <= steps[0]);
	REQUIRE(steps[SHARE_FORMS - 1u] < steps[1]);
	shared_chunks = false;
	ladder_halves = false;
	chunk_rows = CHUNK_ROWS;
	one_form = false;
	prompt_lengths = NULL;
}

/* Opens a fixture with the long prompt's first chunk held on its card, behind a decoder's first tokens (decoder 1: in
 * turns with the prompts; 2: in its lane), until the short prompts of a case of mixed_chunks_run are submitted. */
static void mixed_prompts_open(struct fixture *fixture, uint32_t decoder,
			       uint32_t own, bool holds_mixed,
			       struct trace traces[SESSIONS])
{
	const struct timespec pause = { 0, DELAY_NS };
	lane_beside = decoder + 1u == MIXED_DECODERS ? 1u : 0u;
	open_fixture(fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	lane_beside = 0;
	atomic_store(&fixture->holds_mixed, holds_mixed);
	if (decoder != 0) {
		submit_rows(fixture, 0, prompt, 0, SHORT_PROMPT, SHORT_LIMIT);
		while (traces[0].count < WARM_TOKENS)
			REQUIRE(!take(fixture, traces));
	}
	atomic_store(&fixture->holds_chunks, true);
	submit(fixture, LONG_SLOT);
	while (!atomic_load(&fixture->is_begun))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	for (uint32_t slot = decoder != 0 ? 1u : 0u; slot < SHORT_OWNERS;
	     slot++)
		if (own == MIXED_ALL || own == slot)
			submit(fixture, slot);
	atomic_store(&fixture->holds_chunks, false);
}

/* --prefill_mixed_chunks: one short prompt, then all of them, behind a long one already read, without a decoder and
 * with one: each prompt its solo bits; a short prompt's first token no later than with chunks of one kind, but for a
 * chunk planned before it came; the long prompt in at most MIXED_LATER_STEPS more steps than alone; and a prompt
 * cancelled there leaves the others theirs. */
static void mixed_chunks_run(void)
{
	static const uint32_t lengths[SESSIONS] = { 499u, 61u, 875u, 13u,
						    LONG_PROMPT };
	static struct trace solo[SESSIONS], decoding, traces[SESSIONS];
	struct fixture fixture;
	memset(solo, 0, sizeof(solo));
	memset(traces, 0, sizeof(traces));
	one_form = true;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	submit(&fixture, 0);
	while (!take(&fixture, traces)) {
	}
	close_fixture(&fixture);
	decoding = traces[0];
	prompt_lengths = lengths;
	/* alone: the same bits in own, shared and mixed chunks, and the last in no more steps than shared ones */
	uint32_t alone[SHARE_MODES] = { 0 }, long_alone = 0;
	for (uint32_t run = 0; run < SHARE_MODES * SESSIONS; run++) {
		const uint32_t mode = run % SHARE_MODES,
			       slot = run / SHARE_MODES;
		shared_chunks = mode != 0;
		mixed_chunks = mode + 1u == SHARE_MODES;
		memset(traces, 0, sizeof(traces));
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		submit(&fixture, slot);
		while (!take(&fixture, traces)) {
		}
		close_fixture(&fixture);
		if (mode == 0)
			solo[slot] = traces[slot];
		alone[mode] = fixture.first_draws[slot];
		REQUIRE(same_events(&solo[slot], &traces[slot]) &&
			fixture.mixed_steps == 0 &&
			(!mixed_chunks || alone[mode] <= alone[mode - 1u]));
		if (slot == LONG_SLOT) /* the last mode's */
			long_alone = fixture.long_steps;
	}
	shared_chunks = true;
	uint32_t drawn[SWITCH_VALUES] = { 0 };
	for (uint32_t run = 0;
	     run < MIXED_DECODERS * (MIXED_ALL + 1u) * SWITCH_VALUES; run++) {
		const uint32_t mixes = run % SWITCH_VALUES,
			       own = run / SWITCH_VALUES % (MIXED_ALL + 1u),
			       decoder = run / SWITCH_VALUES / (MIXED_ALL + 1u);
		if (decoder != 0 && own == 0)
			continue; /* the decoder's slot */
		mixed_chunks = mixes != 0;
		memset(traces, 0, sizeof(traces));
		mixed_prompts_open(&fixture, decoder, own, false, traces);
		/* the long prompt, the decoder and the short ones, whose first slot is the decoder's */
		const uint32_t shorts = own != MIXED_ALL ? 1u :
					decoder != 0	 ? SHORT_OWNERS - 1u :
							   SHORT_OWNERS;
		const uint32_t finals_due =
			1u + shorts + (decoder != 0 ? 1u : 0u);
		for (uint32_t finals = 0; finals < finals_due;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		uint32_t last = 0;
		for (uint32_t slot = 0; slot < SHORT_OWNERS; slot++) {
			if (slot == 0 && decoder != 0) {
				REQUIRE(same_events(&decoding, &traces[slot]));
				continue;
			}
			if (own != MIXED_ALL && own != slot)
				continue;
			REQUIRE(same_events(&solo[slot], &traces[slot]));
			last = fixture.first_draws[slot] > last ?
				       fixture.first_draws[slot] :
				       last;
		}
		REQUIRE(same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
		drawn[mixes] = last;
		printf("mixed chunks=%u, decoder %u, %s %u: last first token at step %u, the long prompt in %u steps"
		       " (alone %u), at most %u in a row beside it, %u chunks mixed\n",
		       mixes, decoder,
		       own == MIXED_ALL ? "all short prompts, slots" :
					  "a prompt of tokens",
		       own == MIXED_ALL ? SHORT_OWNERS : lengths[own], last,
		       fixture.long_steps, long_alone,
		       fixture.most_steps_beside, fixture.mixed_steps);
		/* two thin steps hold the shortest: it takes no chunk */
		REQUIRE(decoder == 0 || fixture.form_chunks[1] != 0);
		REQUIRE((fixture.mixed_steps != 0) ==
			(mixes != 0 &&
			 (own == MIXED_ALL || lengths[own] > MIXED_THIN_ROWS)));
		if (mixes != 0)
			REQUIRE(fixture.long_steps <=
					long_alone + MIXED_LATER_STEPS &&
				(decoder != 0 || drawn[1] <= drawn[0] + 1u));
	}
	/* a chunk with rows of all of them on the card: the long prompt cancelled, then the longest of the others */
	const struct timespec pause = { 0, DELAY_NS };
	const uint32_t cancelled[] = { LONG_SLOT, MIXED_LONGEST };
	for (uint32_t run = 0; run < SWITCH_VALUES; run++) {
		memset(traces, 0, sizeof(traces));
		mixed_prompts_open(&fixture, 0, MIXED_ALL, true, traces);
		while (!atomic_load(&fixture.is_mixed))
			REQUIRE(nanosleep(&pause, NULL) == 0);
		REQUIRE(engine_cancel(fixture.engine, cancelled[run]) ==
			STATUS_OK);
		atomic_store(&fixture.holds_mixed, false);
		for (uint32_t finals = 0; finals < SESSIONS;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		for (uint32_t slot = 0; slot < SESSIONS; slot++)
			REQUIRE(slot == cancelled[run] ?
					last_kind(&traces[slot]) ==
						GENERATION_EVENT_CANCELLED :
					same_events(&solo[slot],
						    &traces[slot]));
	}
	shared_chunks = false;
	mixed_chunks = false;
	one_form = false;
	prompt_lengths = NULL;
}

/* prefill_first, with a decode lane and without: another prompt submitted at slot while the first chunk of the one at
 * long_slot is on the card, whose later chunks stay there from step MIXED_SHORT_STEPS on while holds_later. */
static void first_later_open(struct fixture *fixture, bool has_lane,
			     uint32_t long_slot, uint32_t slot,
			     bool holds_later)
{
	const struct timespec pause = { 0, DELAY_NS };
	lane_beside = has_lane ? 1u : 0u;
	open_fixture(fixture, false, 0, 1u, 0, PIPELINE_DEPTH, 1u, 0, true);
	lane_beside = 0;
	fixture->long_slot = long_slot;
	atomic_store(&fixture->holds_chunks, true);
	submit(fixture, long_slot);
	while (!atomic_load(&fixture->is_begun))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	submit(fixture, slot);
	if (holds_later) {
		REQUIRE(engine_cancel(fixture->engine, slot) == STATUS_OK);
		atomic_store(&fixture->steps_let, MIXED_SHORT_STEPS);
	} else
		atomic_store(&fixture->holds_chunks, false);
}

/* mixed_first_run's short prompt behind a long one's first chunk, in its own turn: its steps go before the long one's
 * chunks there too. And a prompt cancelled during that first chunk, with mixed chunks and without: it ends while the
 * long one's chunks are read, which draws what it draws alone. */
static void first_later_runs(const struct trace solo[SESSIONS])
{
	static const uint32_t long_slots[SWITCH_VALUES] = { SECOND_LONG_SLOT,
							    LONG_SLOT };
	static struct trace traces[SESSIONS];
	struct fixture fixture;
	for (uint32_t run = 0; run < SWITCH_VALUES * SWITCH_VALUES; run++) {
		const uint32_t long_slot = long_slots[run % SWITCH_VALUES];
		mixed_chunks = true;
		memset(traces, 0, sizeof(traces));
		first_later_open(&fixture, run >= SWITCH_VALUES, long_slot,
				 MIXED_SHORT_SLOT, false);
		for (uint32_t finals = 0; finals < SWITCH_VALUES;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		printf("prefill_first, %s: %u tokens behind slot %u's first chunk: first token at step %u\n",
		       run >= SWITCH_VALUES ? "a lane" : "no lane",
		       MIXED_SHORT_TOKENS, long_slot,
		       fixture.first_draws[MIXED_SHORT_SLOT]);
		REQUIRE(same_events(&solo[MIXED_SHORT_SLOT],
				    &traces[MIXED_SHORT_SLOT]) &&
			same_events(&solo[long_slot], &traces[long_slot]) &&
			fixture.first_draws[MIXED_SHORT_SLOT] <=
				MIXED_SHORT_STEPS);
	}
	for (uint32_t run = 0; run < SWITCH_VALUES * SWITCH_VALUES; run++) {
		mixed_chunks = run % SWITCH_VALUES != 0;
		memset(traces, 0, sizeof(traces));
		first_later_open(&fixture, run >= SWITCH_VALUES, LONG_SLOT,
				 SECOND_LONG_SLOT, true);
		while (!take(&fixture, traces)) {
		}
		REQUIRE(last_kind(&traces[SECOND_LONG_SLOT]) ==
				GENERATION_EVENT_CANCELLED &&
			traces[LONG_SLOT].count == 0);
		atomic_store(&fixture.holds_chunks, false);
		while (!take(&fixture, traces)) {
		}
		close_fixture(&fixture);
		REQUIRE(same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
	}
}

/* prefill_first without a decode lane: a decoder cancelled while a long prompt's first chunk is on the card, beside
 * thin steps and with BATCH, the shortest order and a decode cap, as TP4_FITQ serves: it ends while the prompt's later
 * chunks wait, which no turn of its own comes between, and the prompt draws what it draws alone. */
static void first_decoder_run(const struct trace solo[SESSIONS], bool batch)
{
	static struct trace traces[SESSIONS];
	const struct timespec pause = { 0, DELAY_NS };
	struct fixture fixture;
	memset(traces, 0, sizeof(traces));
	open_fixture(&fixture, batch, batch ? PREFILL_ORDER_SHORT_ROWS : 0, 1u,
		     batch ? SLICE_ROWS : 0, batch ? 1u : PIPELINE_DEPTH, 1u, 0,
		     true);
	fixture.long_slot = LONG_SLOT;
	submit_rows(&fixture, MIXED_SHORT_SLOT, prompt, 0, SHORT_PROMPT,
		    SHORT_LIMIT);
	while (traces[MIXED_SHORT_SLOT].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	atomic_store(&fixture.holds_chunks, true);
	submit(&fixture, LONG_SLOT);
	while (!atomic_load(&fixture.is_begun))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	REQUIRE(engine_cancel(fixture.engine, MIXED_SHORT_SLOT) == STATUS_OK);
	atomic_store(&fixture.steps_let,
		     fixture.front_steps + MIXED_SHORT_STEPS);
	while (!take(&fixture, traces)) {
	}
	REQUIRE(last_kind(&traces[MIXED_SHORT_SLOT]) ==
			GENERATION_EVENT_CANCELLED &&
		traces[LONG_SLOT].count == 0);
	atomic_store(&fixture.holds_chunks, false);
	while (!take(&fixture, traces)) {
	}
	close_fixture(&fixture);
	printf("prefill_first, %s: a cancelled decoder ended during another prompt's first chunks\n",
	       batch ? "BATCH" : "THIN");
	REQUIRE(same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
}

/* prefill_mixed_chunks with prefill_first: two long prompts and one that two thin steps hold, submitted while the card
 * waits. The short one's steps go first, and the long ones take chunks in turn as without mixed chunks, each with its
 * solo bits. Then first_later_runs and first_decoder_run. */
static void mixed_first_run(void)
{
	static const uint32_t lengths[SESSIONS] = { MIXED_SHORT_TOKENS,
						    LONG_PROMPT, SHORT_PROMPT,
						    SHORT_PROMPT, LONG_PROMPT };
	const uint32_t slots[MIXED_FIRST_PROMPTS] = { SECOND_LONG_SLOT,
						      LONG_SLOT,
						      MIXED_SHORT_SLOT };
	static struct trace solo[SESSIONS], traces[SESSIONS];
	memset(solo, 0, sizeof(solo));
	one_form = true;
	prompt_lengths = lengths;
	shared_chunks = true;
	for (uint32_t run = 0; run < MIXED_FIRST_PROMPTS + SWITCH_VALUES;
	     run++) {
		const bool alone = run < MIXED_FIRST_PROMPTS;
		struct fixture fixture;
		mixed_chunks = run == MIXED_FIRST_PROMPTS + 1u;
		memset(traces, 0, sizeof(traces));
		open_fixture(&fixture, false, 0, 1u, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		fixture.second_slot = SECOND_LONG_SLOT;
		fixture.long_started =
			true; /* the steps before its first count too */
		if (alone)
			submit(&fixture, slots[run]);
		else {
			atomic_store(&fixture.is_held, true);
			submit_rows(&fixture, FILL_SLOT, prompt, 0,
				    SHORT_PROMPT, 1u);
			pipeline_held(&fixture, 1u);
			submit_together(&fixture, slots, MIXED_FIRST_PROMPTS);
		}
		for (uint32_t finals = 0;
		     finals < (alone ? 1u : MIXED_FIRST_PROMPTS + 1u);)
			finals += take(&fixture, alone ? solo : traces) ? 1u :
									  0u;
		close_fixture(&fixture);
		if (alone)
			continue;
		for (uint32_t index = 0; index < MIXED_FIRST_PROMPTS; index++)
			REQUIRE(same_events(&solo[slots[index]],
					    &traces[slots[index]]));
		printf("mixed chunks=%u, prefill_first: %u tokens' first token at step %u, at most %u steps in a row"
		       " beside a long prompt, %u rows left of the other when one draws\n",
		       mixed_chunks ? 1u : 0u, MIXED_SHORT_TOKENS,
		       fixture.first_draws[MIXED_SHORT_SLOT],
		       fixture.most_steps_beside, fixture.behind_rows);
		REQUIRE(fixture.behind_rows <= BEHIND_ROWS_MOST &&
			fixture.most_steps_beside <= MIXED_SHORT_STEPS);
		if (mixed_chunks)
			REQUIRE(fixture.first_draws[MIXED_SHORT_SLOT] <=
				MIXED_SHORT_STEPS);
	}
	first_later_runs(solo);
	shared_chunks = false;
	mixed_chunks = false;
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		first_decoder_run(solo, batch != 0);
	one_form = false;
	prompt_lengths = NULL;
}

/* prefill_mixed_chunks: a follow-up behind a slot's kept tokens, its rows far from those of the long prompt read beside
 * it, draws what it draws with nothing beside it. */
static void mixed_follower_run(void)
{
	static struct trace traces[SWITCH_VALUES][SESSIONS];
	const struct timespec pause = { 0, DELAY_NS };
	const uint32_t kept = MIXED_FOLLOWER_KEPT -
			      MIXED_FOLLOWER_KEPT % TEST_STEP_KEPT_GRANULE;
	memset(traces, 0, sizeof(traces));
	one_form = true;
	shared_chunks = true;
	mixed_chunks = true;
	for (uint32_t beside = 0; beside < SWITCH_VALUES; beside++) {
		struct fixture fixture;
		struct trace first[SESSIONS] = { 0 };
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		submit_rows(&fixture, KEPT_SLOT, prompt, 0, MIXED_FOLLOWER_KEPT,
			    KEPT_LIMIT);
		while (!take(&fixture, first)) {
		}
		if (beside != 0) {
			atomic_store(&fixture.is_begun, false);
			atomic_store(&fixture.holds_chunks, true);
			submit(&fixture, LONG_SLOT);
			while (!atomic_load(&fixture.is_begun))
				REQUIRE(nanosleep(&pause, NULL) == 0);
		}
		submit_rows(&fixture, KEPT_SLOT, prompt, kept,
			    kept + MIXED_FOLLOWER_ROWS, LONG_LIMIT);
		atomic_store(&fixture.holds_chunks, false);
		for (uint32_t finals = 0; finals <= beside;)
			finals += take(&fixture, traces[beside]) ? 1u : 0u;
		close_fixture(&fixture);
		REQUIRE((fixture.mixed_steps != 0) == (beside != 0));
	}
	REQUIRE(same_events(&traces[0][KEPT_SLOT], &traces[1][KEPT_SLOT]));
	shared_chunks = false;
	mixed_chunks = false;
	one_form = false;
}

/* The rows of the largest chunk on the card that began with a row of slot's prompt. */
static uint32_t largest_chunk_of(uint32_t slot)
{
	uint32_t rows = 0;
	for (uint32_t at = 0; at < atomic_load(&chunks_run.count); at++)
		if (chunks_run.chunks[at].first.session_slot == slot &&
		    chunks_run.chunks[at].row_count > rows)
			rows = chunks_run.chunks[at].row_count;
	return rows;
}

/* prefill_shared_chunks: a prompt whose first chunk takes off behind a thin step of a decoder's and a short prompt's
 * rows, after a long prompt was read beside that decoder or after none: its chunks hold the same rows either way, a
 * pipeline depth's part of it at most, for the long one's bound has ended with it. */
static void shared_bound_run(void)
{
	static const uint32_t lengths[SESSIONS] = { SHORT_PROMPT, SHORT_PROMPT,
						    BOUND_PROMPT, SHORT_PROMPT,
						    LONG_PROMPT };
	static const uint32_t slots[] = { BOUND_SLOT - 1u, BOUND_SLOT };
	static struct trace traces[SWITCH_VALUES][SESSIONS];
	uint32_t largest[SWITCH_VALUES];
	memset(traces, 0, sizeof(traces));
	one_form = true;
	prompt_lengths = lengths;
	shared_chunks = true;
	for (uint32_t behind = 0; behind < SWITCH_VALUES; behind++) {
		struct fixture fixture;
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		atomic_store(&chunks_run.count, 0u);
		fixture.second_slot = BOUND_SLOT;
		submit_rows(&fixture, 0, prompt, 0, SHORT_PROMPT, SHORT_LIMIT);
		if (behind != 0)
			submit(&fixture, LONG_SLOT);
		uint32_t finals = 0;
		while (finals < behind || traces[behind][0].count < WARM_TOKENS)
			finals += take(&fixture, traces[behind]) ? 1u : 0u;
		/* a step of the decoder's is on the card until both are there: the engine finds them as it lands */
		submit_together(&fixture, slots, SWITCH_VALUES);
		while (finals < behind + BOUND_SLOT + 1u)
			finals += take(&fixture, traces[behind]) ? 1u : 0u;
		close_fixture(&fixture);
		largest[behind] = largest_chunk_of(BOUND_SLOT);
	}
	printf("a later prompt of %u tokens beside a decoder: chunks of %u rows at most, %u behind a long prompt\n",
	       BOUND_PROMPT, largest[0], largest[1]);
	REQUIRE(largest[0] != 0 && largest[0] < CHUNK_ROWS &&
		largest[1] == largest[0]);
	for (uint32_t slot = 0; slot <= BOUND_SLOT; slot++)
		REQUIRE(same_events(&traces[0][slot], &traces[1][slot]));
	shared_chunks = false;
	one_form = false;
	prompt_lengths = NULL;
}

/* prefill_shared_chunks with programs of the relaxed CMP order, whose sums follow a step's rows: refused; the same
 * driver takes the same description without it. */
static void shared_order_refused(void)
{
	struct fixture fixture;
	sums_order = CMP_ORDER_RELAXED;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	engine_destroy(fixture.engine);
	fixture.engine = NULL;
	fixture.description.prefill_shared_chunks = 1u;
	REQUIRE(engine_create(fixture.driver, &fixture.description,
			      &test_engine_model_numbers, THIN_ROWS,
			      &fixture.engine) == STATUS_INVALID_ARGUMENT);
	fixture.description.prefill_shared_chunks = 0;
	fixture.description.prefill_mixed_chunks = 1u; /* no chunk to mix */
	REQUIRE(engine_create(fixture.driver, &fixture.description,
			      &test_engine_model_numbers, THIN_ROWS,
			      &fixture.engine) == STATUS_INVALID_ARGUMENT);
	fixture.description.prefill_mixed_chunks = 0;
	REQUIRE(engine_create(fixture.driver, &fixture.description,
			      &test_engine_model_numbers, THIN_ROWS,
			      &fixture.engine) == STATUS_OK);
	close_fixture(&fixture);
	sums_order = CMP_ORDER_REFERENCE;
}

/* prefill_shared_chunks: a crowd of short prompts beside a long one. A chunk of CROWD_ROWS would hold the runs of more
 * prompts than a flight has owners: it holds at most so many, and every prompt draws what it draws without shared
 * chunks. */
static void shared_crowd_run(void)
{
	static struct trace traces[SWITCH_VALUES][CROWD];
	static uint32_t lengths[CROWD];
	for (uint32_t slot = 0; slot < CROWD;
	     slot++) /* a run of one granule, or of two */
		lengths[slot] =
			(1u + (slot & 1u)) * TEST_STEP_KEPT_GRANULE + 1u;
	lengths[CROWD - 1u] = LONG_PROMPT;
	memset(traces, 0, sizeof(traces));
	one_form = true;
	prompt_lengths = lengths;
	session_count = CROWD;
	chunk_rows = CROWD_ROWS;
	for (uint32_t shares = 0; shares < SWITCH_VALUES; shares++) {
		struct fixture fixture;
		shared_chunks = shares != 0;
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		atomic_store(&fixture.is_held, true);
		for (uint32_t slot = 0; slot < CROWD; slot++)
			submit(&fixture, slot);
		atomic_store(&fixture.is_held, false);
		uint32_t finals = 0;
		while (finals < CROWD)
			finals += take(&fixture, traces[shares]) ? 1u : 0u;
		close_fixture(&fixture);
		printf("a crowd, shared chunks=%u: %u steps, at most %u prompts a chunk\n",
		       shares, fixture.front_steps, fixture.most_prompts);
		REQUIRE(shares == 0 ||
			(fixture.most_prompts > 1u &&
			 fixture.most_prompts <= FLIGHT_MOST_OWNERS));
	}
	for (uint32_t slot = 0; slot < CROWD; slot++)
		REQUIRE(traces[0][slot].count == traces[1][slot].count &&
			memcmp(traces[0][slot].events, traces[1][slot].events,
			       traces[0][slot].count *
				       sizeof(traces[0][slot].events[0])) == 0);
	shared_chunks = false;
	one_form = false;
	prompt_lengths = NULL;
	session_count = SESSIONS;
	chunk_rows = CHUNK_ROWS;
}

/* mixed_run with a lane at PIPELINE_DEPTH, and what its card saw. The decoders start from the highest slot down, so
 * that the turn after the last one's prompt is another decoder's when the long prompt arrives. */
static bool lane_run(const struct trace solo[SESSIONS], uint32_t order,
		     uint32_t first, bool prompt_chunks)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	open_fixture(&fixture, false, order, first, 0, PIPELINE_DEPTH, 1u, 0,
		     prompt_chunks);
	for (uint32_t slot = SHORT_OWNERS; slot-- != 0;) {
		submit(&fixture, slot);
		while (traces[slot].count < WARM_TOKENS)
			REQUIRE(!take(&fixture, traces));
	}
	submit(&fixture, LONG_SLOT);
	uint32_t finals = 0;
	while (finals < SESSIONS)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	bool same = true;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		same = same && solo[slot].count == traces[slot].count &&
		       memcmp(solo[slot].events, traces[slot].events,
			      solo[slot].count *
				      sizeof(solo[slot].events[0])) == 0;
	printf("lane beside=%u images=%u order=%u first=%u prompt_chunks=%u largest=%u"
	       " consecutive=%u: %s; during prefill",
	       lane_beside, takes_images ? 1u : 0u, order, first,
	       prompt_chunks ? 1u : 0u, fixture.largest_chunk,
	       fixture.most_chunks, same ? "solo bits" : "parts from solo");
	uint32_t drawn = 0;
	for (uint32_t slot = 0; slot < SHORT_OWNERS; slot++) {
		drawn += fixture.during_prefill[slot];
		printf(" %u", fixture.during_prefill[slot]);
	}
	printf("\n");
	REQUIRE(fixture.largest_chunk == CHUNK_ROWS);
	REQUIRE(drawn != 0);
	return same;
}

/* Prompts without images that come together beside one decoder of a lane, on a driver with an image encoder: their
 * images turns, each of no work, wait for no step of the decoder's, and their first rows take off beside its next. */
static void prompts_together_run(const struct trace solo[SESSIONS],
				 bool is_queued)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	lane_beside = 1u;
	takes_images = true;
	images_queued = is_queued;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	submit(&fixture, 0);
	while (traces[0].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	atomic_store(&fixture.is_held, true);
	const struct timespec pause = { 0, DELAY_NS };
	while (!atomic_load(&fixture.is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	for (uint32_t slot = 1; slot < SESSIONS; slot++)
		submit(&fixture, slot);
	atomic_store(&fixture.is_held, false);
	uint32_t finals = 0;
	while (finals < SESSIONS)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	lane_beside = 0;
	takes_images = false;
	images_queued = false;
	for (uint32_t slot = 0; slot < SESSIONS; slot++)
		REQUIRE(solo[slot].count == traces[slot].count &&
			memcmp(solo[slot].events, traces[slot].events,
			       solo[slot].count *
				       sizeof(solo[slot].events[0])) == 0);
	printf("prompts together beside a lane's decoder: %u draws of its before their first row\n",
	       fixture.awaited_draws);
	REQUIRE(!fixture.is_awaiting &&
		fixture.awaited_draws <= AWAITED_DRAWS_MOST);
}

/* A decode lane: decoders beside one prompt and beside two, at every order, first and bound of the lane's steps, with
 * and without --prefill_prompt_chunks: the lane takes every decoder's step then, so a prompt's chunks stay whole and
 * every owner keeps solo bits whatever the order; a decoder draws while the prompt is read; the prompt is not starved,
 * nor with an image encoder, whose turn every command waits for. */
static void lane_runs(const struct trace solo[SESSIONS])
{
	for (uint32_t run = 0; run < IMAGE_MODES * PIPELINE_DEPTH; run++) {
		lane_beside = run / IMAGE_MODES + 1u;
		takes_images = run % IMAGE_MODES != 0;
		images_queued = run % IMAGE_MODES == IMAGE_MODES - 1u;
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order++)
			for (uint32_t first = 0; first < SWITCH_VALUES; first++)
				for (uint32_t chunked = 0;
				     chunked < SWITCH_VALUES; chunked++)
					REQUIRE(lane_run(solo, order, first,
							 chunked != 0));
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order += PREFILL_ORDER_SHORTEST)
			concurrent_prompts_run(PIPELINE_DEPTH, order, 0u, true);
	}
	lane_beside = 0;
	takes_images = false;
	images_queued = false;
}

/* lane_turns_run's launch_run: behind the launches that hold the turn's point their queue waits until the point moves
 * on. Not in the stand-in: there the wait would keep the backend's one mutex, and with it the other queue. */
static struct fixture *turn_fixture;

MUST_CHECK static result_status
turn_launch_run(struct device_card *card, const struct kernel_launch *launches,
		uint32_t launch_count)
{
	const struct timespec pause = { 0, DELAY_NS };
	result_status status = test_host_memory_backend.launch_run(
		card, launches, launch_count);
	for (uint32_t point = atomic_load(&turn_fixture->turn_point);
	     status == STATUS_OK &&
	     point == atomic_load(&turn_fixture->point_held) &&
	     (card == turn_fixture->lane_card) ==
		     (point % TURN_POINTS >= POINT_LANE_FRONT &&
		      point % TURN_POINTS < POINT_CHUNK) &&
	     point == atomic_load(&turn_fixture->turn_point);)
		status = nanosleep(&pause, NULL) == 0 ? STATUS_OK :
							STATUS_DEVICE_ERROR;
	return status;
}

/* The next launch of point's kind holds its queue from here on, the queue of the point before goes on; events are taken
 * until one does. */
static void turn_point_reached(struct fixture *fixture,
			       struct trace traces[SESSIONS],
			       enum turn_point point)
{
	const uint32_t next = (atomic_load(&fixture->turn_point) / TURN_POINTS +
			       1u) * TURN_POINTS +
			      (uint32_t)point;
	atomic_store(&fixture->turn_point, next);
	while (atomic_load(&fixture->point_held) != next) {
		bool is_final = false;
		(void)taken_within(fixture, traces, TURN_WAIT_MS, &is_final);
		REQUIRE(!is_final);
	}
}

/* The queue that waits goes on, and none waits from here on. */
static void turn_points_end(struct fixture *fixture)
{
	atomic_store(&fixture->turn_point, atomic_load(&fixture->turn_point) /
							   TURN_POINTS *
							   TURN_POINTS +
						   POINT_NONE);
}

/* With the card's queue still held: every decoder draws on */
static void decoders_go_on(struct fixture *fixture,
			   struct trace traces[SESSIONS], uint32_t decoders)
{
	for (uint32_t slot = 0; slot < decoders; slot++)
		for (const uint32_t count = traces[slot].count + WARM_TOKENS;
		     traces[slot].count < count;)
			REQUIRE(!take(fixture, traces));
}

/* One prompt beside the decoders: it comes while a decoder's step waits at `comes`. Then either the decoders draw on
 * while its first chunk waits on the card, and again while its last step does (`leaves` none), or it is cancelled while
 * a step waits at `leaves`. */
static void turn_prompt_run(struct fixture *fixture,
			    struct trace traces[SESSIONS], uint32_t decoders,
			    enum turn_point comes, enum turn_point leaves)
{
	turn_point_reached(fixture, traces, comes);
	const uint32_t lane_draws = atomic_load(&fixture->lane_draws);
	submit(fixture, LONG_SLOT);
	if (leaves == POINT_NONE) {
		turn_point_reached(fixture, traces, POINT_CHUNK);
		decoders_go_on(fixture, traces, decoders);
		turn_point_reached(fixture, traces, POINT_LAST);
		decoders_go_on(fixture, traces, decoders);
		REQUIRE(atomic_load(&fixture->lane_draws) > lane_draws);
	} else {
		turn_point_reached(fixture, traces, leaves);
		REQUIRE(engine_cancel(fixture->engine, LONG_SLOT) == STATUS_OK);
	}
	turn_points_end(fixture);
	while (!take(fixture, traces)) {
	}
	REQUIRE(last_kind(&traces[LONG_SLOT]) ==
		(uint32_t)(leaves == POINT_NONE ?
				   GENERATION_EVENT_FINISHED_AT_LIMIT :
				   GENERATION_EVENT_CANCELLED));
}

/* An engine with a decode lane and its decoders at work: their own prompts are read, and what was on the lane beside
 * these has landed. */
static void open_turns(struct fixture *fixture, struct trace traces[SESSIONS],
		       uint32_t decoders, uint32_t beside)
{
	turn_fixture = fixture;
	memset(traces, 0, SESSIONS * sizeof(traces[0]));
	lane_beside = beside;
	open_fixture(fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	lane_beside = 0;
	for (uint32_t slot = 0; slot < decoders; slot++)
		submit(fixture, slot);
	for (uint32_t warm = 0; warm < TURN_WARMS; warm++)
		decoders_go_on(fixture, traces, decoders);
}

/* A decoder cancelled at every launch of a lane's step beside a prompt that is read: the prompt and the other decoders
 * keep their solo bits, and it has them up to its end. */
static void lane_leaver_run(const struct trace solo[SESSIONS],
			    enum turn_point leaves, uint32_t decoders)
{
	static struct trace traces[SESSIONS];
	struct fixture fixture;
	open_turns(&fixture, traces, decoders, 1u);
	submit(&fixture, LONG_SLOT);
	turn_point_reached(&fixture, traces, leaves);
	REQUIRE(engine_cancel(fixture.engine, 0) == STATUS_OK);
	turn_points_end(&fixture);
	for (uint32_t finals = 0; finals <= decoders;)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	turn_fixture = NULL;
	REQUIRE(last_kind(&traces[0]) == GENERATION_EVENT_CANCELLED &&
		memcmp(solo[0].events, traces[0].events,
		       (traces[0].count - 1u) * sizeof(solo[0].events[0])) ==
			0 &&
		same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
	for (uint32_t slot = 1; slot < decoders; slot++)
		REQUIRE(same_events(&solo[slot], &traces[slot]));
}

/* A decode lane is the decoders' only while a prompt is read: two prompts one after the other beside decoders, the
 * first coming, ending and cancelled at every launch of a step, also behind its first and its last chunk. Without a
 * prompt no decoder's step is on the lane; with one none but the step in flight as it came is on the card's queue,
 * where it would wait behind the chunks; a decoder changes queues twice a prompt, never between its chunks; and each
 * owner keeps its solo bits. The runs behind these have a prompt that pauses behind each chunk (prefill_decode_share)
 * and ends, or is cancelled behind its first. */
static void lane_turns_run(const struct trace solo[SESSIONS])
{
	static struct trace traces[SESSIONS];
	test_backend.launch_run = turn_launch_run;
	static const enum turn_point paused_leaves[] = { POINT_NONE,
							 POINT_CHUNK };
	const uint32_t paused_from = POINT_LANE_FRONT * TURN_POINTS,
		       paused_runs = POINT_LANE_FRONT * sizeof(paused_leaves) /
				     sizeof(paused_leaves[0]);
	for (uint32_t run = 0; run < paused_from + paused_runs; run++) {
		const enum turn_point
			comes = run % POINT_LANE_FRONT,
			leaves = run < paused_from ?
					 run / POINT_LANE_FRONT :
					 paused_leaves[(run - paused_from) /
						       POINT_LANE_FRONT];
		const uint32_t decoders = (run & 1u) == 0 ? 1u :
							    SHORT_OWNERS - 1u,
			       beside = 1u + (run >> 1u & 1u);
		struct fixture fixture;
		lane_share = run < paused_from ? 0 : TEST_SHARE;
		open_turns(&fixture, traces, decoders, beside);
		const uint32_t lane_draws = atomic_load(&fixture.lane_draws);
		uint32_t changes_before[SHORT_OWNERS];
		for (uint32_t slot = 0; slot < decoders; slot++)
			changes_before[slot] =
				atomic_load(&fixture.queue_changes[slot]);
		decoders_go_on(&fixture, traces, decoders);
		REQUIRE(atomic_load(&fixture.lane_draws) == lane_draws);
		turn_prompt_run(&fixture, traces, decoders, comes, leaves);
		REQUIRE(leaves != POINT_NONE ||
			atomic_load(&fixture.card_draws) == 0);
		if (leaves == POINT_NONE)
			REQUIRE(same_events(&solo[LONG_SLOT],
					    &traces[LONG_SLOT]));
		traces[LONG_SLOT].count = 0;
		turn_prompt_run(&fixture, traces, decoders, comes, POINT_NONE);
		REQUIRE(same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
		uint32_t left = SHORT_LIMIT;
		for (uint32_t slot = 0; slot < decoders; slot++)
			left = SHORT_LIMIT - traces[slot].count < left ?
				       SHORT_LIMIT - traces[slot].count :
				       left;
		for (uint32_t finals = 0; finals < decoders;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		turn_fixture = NULL;
		uint32_t most_changes = 0;
		for (uint32_t slot = 0; slot < decoders; slot++) {
			const uint32_t changes =
				atomic_load(&fixture.queue_changes[slot]) -
				changes_before[slot];
			REQUIRE(same_events(&solo[slot], &traces[slot]) &&
				changes >= TURN_QUEUES &&
				changes <= TURN_CHANGES_MOST &&
				(left < WARM_TOKENS ||
				 fixture.last_queue[slot] == 0));
			most_changes = changes > most_changes ? changes :
								most_changes;
		}
		printf("lane turns: %u decoders, %u steps beside, share %u, a prompt comes at launch %u, %s %u: %u of"
		       " their draws on the lane, %u changes at most, %u left behind the prompts\n",
		       decoders, beside, lane_share, (uint32_t)comes,
		       leaves == POINT_NONE ? "ends" : "cancelled at launch",
		       (uint32_t)leaves,
		       atomic_load(&fixture.lane_draws) - lane_draws,
		       most_changes, left);
	}
	lane_share = 0;
	for (enum turn_point leaves = POINT_LANE_FRONT; leaves < POINT_CHUNK;
	     leaves++) {
		lane_leaver_run(solo, leaves, 1u);
		lane_leaver_run(solo, leaves, SHORT_OWNERS - 1u);
	}
	test_backend.launch_run = test_host_memory_backend.launch_run;
}

/* prefill_decode_share: a chunk lasts a hundred launches of a decode round, so as much time again holds many of them;
 * every owner keeps solo bits. The engine counts the rounds by its clock, which here is share_clock: only the launches'
 * times move it, so that at depth 1 the rounds are the same in every run, however busy the machine is. At more the
 * card's worker moves it beside the engine's thread, and whose step a time falls to is the threads' order; and a build
 * without the checks has the system's clock, on which a busy machine's rounds may last as long as a chunk: in both the
 * rounds are printed, not held to a number. */
static void batch_shared_run(uint32_t length, uint32_t kept, bool decoder,
			     bool cancel, uint32_t rows);

static void share_runs(const struct trace solo[SESSIONS])
{
	decode_share = TEST_SHARE;
#if CHECKING_HOOKS_ENABLED
	atomic_store(&share_clock_ns, SHARE_CLOCK_START);
	engine_clock_seam = share_clock;
	engine_is_timed = true;
	test_backend.download_begin = share_download_begin;
	test_backend.upload_wait = share_upload_wait;
	test_backend.launch_wait = share_launch_wait;
#endif
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++)
			for (uint32_t order = 0;
			     order <= PREFILL_ORDER_SHORTEST;
			     order += PREFILL_ORDER_SHORTEST)
				for (uint32_t owners = 1;
				     owners <= SHORT_OWNERS;
				     owners += SHORT_OWNERS - 1u)
					REQUIRE(mixed_run(solo, batch != 0,
							  depth, order, 1,
							  SLICE_ROWS, 1u,
							  owners, 0, false));
	batch_shared_run(BATCH_LONG, 0, true, false, BATCH_ROWS);
#if CHECKING_HOOKS_ENABLED
	engine_clock_seam = NULL;
	engine_is_timed = false;
	test_backend.download_begin = test_host_memory_backend.download_begin;
	test_backend.upload_wait = test_host_memory_backend.upload_wait;
	test_backend.launch_wait = test_host_memory_backend.launch_wait;
#endif
	decode_share = 0;
}

/* One prompt of kept_prefixes_run on KEPT_SLOT behind its kept tokens, to its final event. */
static struct trace kept_run(struct fixture *fixture, uint32_t length,
			     uint32_t kept)
{
	struct trace traces[SESSIONS] = { 0 };
	struct trace *const own = &traces[KEPT_SLOT];
	const struct generation_command_record command = {
		.new_token_ids = prompt + kept,
		.session_slot = KEPT_SLOT,
		.kept_token_count = kept,
		.new_token_count = length - kept,
		.generated_token_limit = KEPT_LIMIT,
		.sampler_top_p = 1.0f,
		.request_tag = KEPT_SLOT + 1u
	};
	REQUIRE(engine_submit(fixture->engine, &command) == STATUS_OK);
	while (own->count == 0 || own->events[own->count - 1u].event_kind ==
					  GENERATION_EVENT_TOKEN)
		(void)take(fixture, traces);
	return *own;
}

/* What the server keeps for a prompt behind held_count of a slot's tokens (server.c's server_prefix_kept, whose own
 * test is prefix_boundary_test): whole pairs of their common beginning, all of them from reuse_tokens on, fewer only as
 * engine_thin_prefix gives them of the thin ones. */
static uint32_t kept_of(const struct fixture *fixture,
			const struct session_state *state, const uint32_t *held,
			uint32_t held_count, uint32_t length,
			uint32_t reuse_tokens)
{
	uint32_t common = 0;
	while (common < held_count && common + 1u < length &&
	       held[common] == prompt[common])
		common++;
	common -= common % test_engine_model_numbers.kept_granule;
	return common >= reuse_tokens ?
		       common :
		       engine_thin_prefix(fixture->engine, length,
					  common < state->thin_count ?
						  common :
						  state->thin_count);
}

/* Every ordered pair of prompts of these lengths, one behind the other on one slot, all with the same first tokens,
 * the server's rule choosing the kept ones. With --prefix_reuse_tokens at a chunk's rows each prompt has its cold
 * read's tokens and logits wherever fewer are kept, and a short one sent again is not read again whole; with 0
 * (v0.0.15: any prefix) a short prompt behind one that began with a chunk parts from its cold read. */
static void kept_prefixes_run(bool batch, uint32_t depth, uint32_t reuse_tokens)
{
	static const uint32_t lengths[KEPT_PROMPTS] = { 3u,  19u, 40u, 41u,
							43u, 64u, 65u, 100u };
	/* what the same prompt keeps of itself: up to its last row, or a pair sooner where that row would run alone and
	 * the cold read's last step has more; 65 and 100 keep a chunk's rows or more */
	static const uint32_t repeated[KEPT_PROMPTS] = { 0u,  16u, 38u, 40u,
							 40u, 62u, 64u, 98u };
	static uint32_t held[CONTEXT];
	struct trace cold[KEPT_PROMPTS];
	struct fixture fixture;
	lone_head = !batch;
	for (uint32_t index = 0; index < KEPT_PROMPTS; index++) {
		open_fixture(&fixture, batch, 0, 0, 0, depth, 1, 0, true);
		cold[index] = kept_run(&fixture, lengths[index], 0);
		close_fixture(&fixture);
	}
	open_fixture(&fixture, batch, 0, 0, 0, depth, 1, 0, true);
	struct session_state state = { 0 };
	uint32_t held_count = 0, parted = 0, before = KEPT_PROMPTS;
	for (uint32_t run = 0; run < KEPT_PAIR * KEPT_PROMPTS * KEPT_PROMPTS;
	     run++) {
		const uint32_t pair = run / KEPT_PAIR;
		const uint32_t index = run % KEPT_PAIR == 0 ?
					       pair / KEPT_PROMPTS :
					       pair % KEPT_PROMPTS;
		const uint32_t length = lengths[index],
			       kept = kept_of(&fixture, &state, held,
					      held_count, length, reuse_tokens);
		const struct trace warm = kept_run(&fixture, length, kept);
		const bool same = warm.count == cold[index].count &&
				  memcmp(warm.events, cold[index].events,
					 warm.count * sizeof(warm.events[0])) ==
					  0;
		parted += same ? 0u : 1u;
		if (reuse_tokens != 0) {
			REQUIRE(same || kept >= STEP_WIDE_LEAST_ROWS);
			REQUIRE(index != before || kept == repeated[index]);
		}
		before = index;
		REQUIRE(engine_session_state(fixture.engine, KEPT_SLOT,
					     &state) == STATUS_OK);
		memcpy(held, prompt, length * sizeof(*held));
		for (uint32_t token = 0; token + 1u < warm.count; token++)
			held[length + token] = warm.events[token].token_id;
		held_count = warm.events[warm.count - 1u].session_token_count -
			     1u; /* its last token has not run */
	}
	close_fixture(&fixture);
	lone_head = false;
	printf("kept prefixes %s depth=%u prefix_reuse_tokens=%u: %u of %u prompts part from their cold read\n",
	       batch ? "BATCH" : "THIN", depth, reuse_tokens, parted,
	       KEPT_PAIR * KEPT_PROMPTS * KEPT_PROMPTS);
	REQUIRE(reuse_tokens != 0 || parted != 0);
}

/* Prompts without images on a driver with an image encoder: the first one of all, or the attach of a queue of images,
 * writes every slot's record (none), so no later one, on whichever slot, lands the pipeline before it starts. */
static void later_prompts_run(bool is_queued)
{
	struct fixture fixture;
	takes_images = true;
	images_queued = is_queued;
	image_records = 0;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	struct trace first[SESSIONS] = { 0 };
	submit(&fixture, 0);
	while (!take(&fixture, first)) {
	}
	for (uint32_t round = 0; round < LATER_ROUNDS; round++) {
		struct trace traces[SESSIONS] = { 0 };
		for (uint32_t slot = 0; slot < SESSIONS; slot++)
			submit(&fixture, slot);
		uint32_t finals = 0;
		while (finals < SESSIONS)
			finals += take(&fixture, traces) ? 1u : 0u;
	}
	close_fixture(&fixture);
	takes_images = false;
	images_queued = false;
	printf("prompts without images: %u records written for %u prompts of %u slots\n",
	       image_records, 1u + LATER_ROUNDS * SESSIONS, SESSIONS);
	REQUIRE(image_records == SESSIONS);
}

/* An even prompt's last FULL row is G itself. Check its live layers before
 * allowing that checkpoint to outlive the ring. Exercise both copy paths. */
static void padded_checkpoint_run(uint32_t depth, uint32_t count)
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	const uint32_t boundary = (count - 1u) & ~(TEST_KEPT_GRANULE - 1u);
	padded_end = keeps_windows = takes_images = true;
	atomic_store(&chunks_run.count, 0);
	open_fixture(&fixture, false, 0, 0, 0, depth, 1, 0, false);
	submit_rows(&fixture, LONG_SLOT, prompt, 0, count, TEST_KEPT_LAG + 1u);
	while (!take(&fixture, traces))
		traces[LONG_SLOT].count = 0;
	REQUIRE(last_kind(&traces[LONG_SLOT]) ==
		GENERATION_EVENT_FINISHED_AT_LIMIT);
	REQUIRE(atomic_load(&chunks_run.count) == 1u);
	const struct chunk_ends *const pass = chunks_run.chunks;
	REQUIRE(pass->row_count == count - 1u &&
		(pass->last.flags & STEP_ROW_PADDED) != 0);
	REQUIRE(STEP_ROW_CONE_LAYERS(pass->last.flags) ==
		TEST_CONE_LAYER_COUNT - (boundary == count - 1u ? 1u : 0u));
	struct session_state state;
	REQUIRE(engine_session_state(fixture.engine, LONG_SLOT, &state) ==
			STATUS_OK &&
		state.decoder_from == boundary &&
		state.checkpoint_count == boundary &&
		state.reach_count - boundary > TEST_KEPT_LAG);
	submit_rows(&fixture, LONG_SLOT, prompt, boundary, count, 1u);
	while (!take(&fixture, traces)) {
	}
	REQUIRE(last_kind(&traces[LONG_SLOT]) ==
			GENERATION_EVENT_FINISHED_AT_LIMIT &&
		fixture.engine->live.checkpoints_restored == 1u);
	close_fixture(&fixture);
	padded_end = keeps_windows = takes_images = false;
}

/* The checkpoint of slot 0: the rows before its boundary as the ring holds them. */
static bool window_is_kept(const struct fixture *fixture, uint32_t boundary)
{
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(fixture->card);
	return boundary != 0 && boundary < SHORT_PROMPT &&
	       memcmp(arena + WINDOWS_OFFSET, arena + STATE_OFFSET,
		      boundary * sizeof(uint32_t)) == 0;
}

/* A short prompt that ends while a long one is read, on a driver that keeps each prompt's window: the long prompt's
 * next step is in flight before the short one's end has landed, and the window holds the rows before its boundary.
 * With a follower the session is stopped while that last step is still on the card, and the next prompt takes the slot
 * as soon as the engine gives it back: the stopped one again behind its kept rows, or another one from the start. */
static void prompt_ends_run(const struct trace solo[SESSIONS],
			    enum follower follower)
{
	struct fixture fixture;
	struct trace other = { 0 }, traces[SESSIONS] = { 0 };
	const uint32_t *const follows =
		prompt + (follower == FOLLOWER_OTHER ? 1u : 0u);
	if (follower == FOLLOWER_OTHER) {
		open_fixture(&fixture, false, 0, 0, 0, 1u, 1u, 0, false);
		submit_rows(&fixture, 0, follows, 0, SHORT_PROMPT, SHORT_LIMIT);
		while (!take(&fixture, traces)) {
		}
		other = traces[0];
		traces[0] = (struct trace){ 0 };
		close_fixture(&fixture);
	}
	keeps_windows = true;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	atomic_store(&fixture.awaits_stop, follower != FOLLOWER_NONE);
	atomic_store(&fixture.is_held, true);
	submit(&fixture, LONG_SLOT);
	const struct timespec pause = { 0, DELAY_NS };
	while (!atomic_load(&fixture.is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	submit(&fixture, 0);
	atomic_store(&fixture.is_held, false);
	uint32_t finals = 0;
	if (follower != FOLLOWER_NONE) {
		while (!atomic_load(&fixture.is_ending))
			REQUIRE(nanosleep(&pause, NULL) == 0);
		REQUIRE(engine_cancel(fixture.engine, 0) == STATUS_OK);
		atomic_store(&fixture.awaits_stop, false);
		/* the token that step drew, then the stop */
		while (last_kind(&traces[0]) == GENERATION_EVENT_TOKEN)
			finals += take(&fixture, traces) ? 1u : 0u;
		REQUIRE(last_kind(&traces[0]) == GENERATION_EVENT_CANCELLED);
		const uint32_t kept = fixture.engine->slots[0].checkpoint_count;
		REQUIRE(window_is_kept(&fixture, kept));
		traces[0] = (struct trace){ 0 };
		submit_rows(&fixture, 0, follows,
			    follower == FOLLOWER_KEPT ? kept : 0u, SHORT_PROMPT,
			    SHORT_LIMIT);
		finals--;
	}
	while (finals < ENDING_PROMPTS)
		finals += take(&fixture, traces) ? 1u : 0u;
	const uint32_t boundary = fixture.engine->slots[0].checkpoint_count;
	const bool is_kept = window_is_kept(&fixture, boundary);
	close_fixture(&fixture);
	keeps_windows = false;
	printf("a prompt's end amid another, follower %u: %u with a next step in flight, a window of %u rows\n",
	       (unsigned int)follower, fixture.ends_followed, boundary);
	REQUIRE(fixture.ends_followed != 0 && is_kept);
	REQUIRE(same_events(follower == FOLLOWER_OTHER ? &other : &solo[0],
			    &traces[0]) &&
		same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
}

/* Prompts taken together from slot first on: IMAGE_SLOT's prompt with its images, the next one's of text, which comes
 * as the last image of the first window is encoded: a chunk of its own goes between two images, and it would end before
 * the first step of the other's. */
static void image_prompts_take(struct fixture *fixture, uint32_t first,
			       uint32_t count, struct trace traces[SESSIONS])
{
	atomic_store(&fixture->is_held, true);
	const struct timespec pause = { 0, DELAY_NS };
	for (uint32_t slot = first; slot < first + count; slot++) {
		submit_rows(fixture, slot,
			    slot == IMAGE_SLOT ? image_prompt : prompt, 0,
			    slot == IMAGE_SLOT ? IMAGE_PROMPT : LONG_PROMPT,
			    LONG_LIMIT);
		while (slot == IMAGE_SLOT &&
		       atomic_load(&fixture->encoded) < IMAGE_RESIDENT)
			REQUIRE(nanosleep(&pause, NULL) == 0);
	}
	atomic_store(&fixture->is_held, false);
	for (uint32_t finals = 0; finals < count;)
		finals += take(fixture, traces) ? 1u : 0u;
}

static void images_submit(struct fixture *fixture)
{
	submit_rows(fixture, IMAGE_SLOT, image_prompt, 0, IMAGE_PROMPT,
		    LONG_LIMIT);
}

/* On their queue a prompt's images are encoded beside the steps of a decoder in its lane, whose tokens and the
 * prompt's stay what each draws alone. */
static void images_beside_decoder_run(const struct trace *solo)
{
	static struct trace alone[SESSIONS], traces[SESSIONS];
	struct fixture fixture;
	const uint32_t decoder = IMAGE_SLOT + 1u;
	memset(alone, 0, sizeof(alone));
	memset(traces, 0, sizeof(traces));
	lane_beside = 1u;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	submit(&fixture, decoder);
	while (!take(&fixture, alone)) {
	}
	close_fixture(&fixture);
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	submit(&fixture, decoder);
	while (traces[decoder].count < WARM_TOKENS)
		REQUIRE(!take(&fixture, traces));
	images_submit(&fixture);
	for (uint32_t finals = 0; finals < IMAGE_PROMPTS;)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	lane_beside = 0;
	printf("images beside a decoder: %u of %u encoded beside its steps\n",
	       fixture.encoded_beside, fixture.encoded);
	REQUIRE(same_events(solo, &traces[IMAGE_SLOT]) &&
		same_events(&alone[decoder], &traces[decoder]) &&
		fixture.encoded == IMAGE_MAX_IMAGES &&
		fixture.encoded_beside != 0 && fixture.form_chunks[1] != 0);
}

/* What a caller of the idle cards finds: whether the queue's image has landed */
struct idle_look {
	uint64_t looks; /* at the image queue's mark so far */
	uint32_t calls;
};
static MUST_CHECK result_status idle_looks(void *context)
{
	struct idle_look *const look = context;
	look->calls++;
	look->looks = test_host_memory_backend_mark_polls(IMAGE_QUEUE);
	return STATUS_OK;
}

/* Asks for the engine's state until told to stop, so that whoever gives up the engine's lock waits to have it back */
struct state_asker {
	struct inference_engine *engine;
	atomic_bool is_over;
};
static void *states_asked(void *argument)
{
	struct state_asker *const asker = argument;
	while (!atomic_load(&asker->is_over))
		if (engine_failure(asker->engine) != STATUS_OK)
			break;
	return NULL;
}

/* With an image queue: a request that comes just as the engine runs out of work, behind the last one's end (taken
 * without a pause) or behind a call for the idle cards, is read at once and not only once something else comes,
 * WAKE_TURNS times beside a thread that takes the lock whenever it is free. It guards the gate of the images' look: a
 * turn in which no prompt waits for images keeps the lock from its look at the commands to its sleep. That a turn
 * which gives it up sleeps over nothing is request_before_sleep_run's to show. */
static void wakes_kept_run(void)
{
	struct fixture fixture;
	struct idle_look look = { 0 };
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	struct state_asker asker = { .engine = fixture.engine };
	pthread_t thread;
	REQUIRE(pthread_create(&thread, NULL, states_asked, &asker) == 0);
	for (uint32_t turn = 0; turn < WAKE_TURNS; turn++) {
		submit_rows(&fixture, IMAGE_SLOT + 1u, prompt, 0, 1u, 1u);
		struct generation_event event = { 0 };
		struct timespec began, now;
		REQUIRE(clock_gettime(CLOCK_MONOTONIC, &began) == 0);
		while (event.event_kind == GENERATION_EVENT_TOKEN) {
			bool is_taken = false;
			REQUIRE(engine_next_event(fixture.engine, &event,
						  &is_taken) == STATUS_OK &&
				clock_gettime(CLOCK_MONOTONIC, &now) == 0 &&
				now.tv_sec - began.tv_sec < WAKE_SECONDS);
		}
		REQUIRE(event.event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT);
		if (turn % SWITCH_VALUES != 0)
			REQUIRE(engine_idle_call(fixture.engine, idle_looks,
						 &look, WAIT_NS) == STATUS_OK);
	}
	atomic_store(&asker.is_over, true);
	REQUIRE(pthread_join(thread, NULL) == 0);
	close_fixture(&fixture);
	REQUIRE(look.calls == WAKE_TURNS / SWITCH_VALUES);
	printf("requests behind an engine just out of work: %u read\n",
	       WAKE_TURNS);
}

#if CHECKING_HOOKS_ENABLED
static struct fixture *seam_fixture;
static atomic_bool seam_is_due;
static void request_before_sleep(struct inference_engine *engine)
{
	(void)engine;
	if (atomic_exchange(&seam_is_due, false))
		submit(seam_fixture, SEAM_SLOT);
}

static struct chunk_list chunks_named;
static void chunk_named(const struct step_row_record *rows, uint32_t row_count)
{
	chunk_listed(&chunks_named, rows, row_count);
}

/* The rows that step_chunk_expected names behind a chunk: of a prompt alone every chunk but its first has been named
 * before it runs, row for row; of two prompts beside a decoder most have, and every prompt keeps its solo events. */
static void named_chunks_run(const struct trace solo[SESSIONS])
{
	static const uint32_t slots[] = { LONG_SLOT, SECOND_LONG_SLOT };
	for (uint32_t prompts = 1; prompts <= SWITCH_VALUES; prompts++) {
		struct fixture fixture;
		struct trace traces[SESSIONS] = { 0 };
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		fixture.second_slot = SECOND_LONG_SLOT;
		atomic_store(&chunks_run.count, 0u);
		atomic_store(&chunks_named.count, 0u);
		step_expected_seam = chunk_named;
		if (prompts == 1u) {
			submit(&fixture, slots[0]);
		} else {
			submit(&fixture, 0);
			while (traces[0].count < WARM_TOKENS)
				REQUIRE(!take(&fixture, traces));
			submit_together(&fixture, slots, prompts);
		}
		const uint32_t commands = prompts == 1u ? 1u : prompts + 1u;
		uint32_t finals = 0;
		while (finals < commands)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		step_expected_seam = NULL;
		REQUIRE(same_events(&solo[LONG_SLOT], &traces[LONG_SLOT]));
		const uint32_t ran = atomic_load(&chunks_run.count),
			       named = atomic_load(&chunks_named.count);
		uint32_t found = 0;
		for (uint32_t chunk = 0; chunk < ran; chunk++) {
			uint32_t at = 0;
			while (at < named &&
			       memcmp(&chunks_named.chunks[at],
				      &chunks_run.chunks[chunk],
				      sizeof(chunks_run.chunks[chunk])) != 0)
				at++;
			found += at < named ? 1u : 0u;
		}
		printf("named chunks, %u prompts: %u of %u chunks were named before, in %u forecasts\n",
		       prompts, found, ran, named);
		REQUIRE(ran > SWITCH_VALUES && ran < NAMED_MOST &&
			(prompts == 1u ? found + 1u == ran :
					 found * SWITCH_VALUES >= ran));
	}
}

/* A request that comes while the lock is open between a turn's looks and its sleep (engine_sleep_seam) is read by the
 * next turn: behind the last request's end nothing else comes that would wake the engine. */
static void request_before_sleep_run(const struct trace solo[SESSIONS])
{
	struct fixture fixture;
	struct trace traces[SESSIONS] = { 0 };
	seam_fixture = &fixture;
	engine_sleep_seam = request_before_sleep;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	submit(&fixture, 0);
	REQUIRE(!take(&fixture, traces)); /* amid its tokens */
	atomic_store(&seam_is_due, true);
	for (uint32_t finals = 0; finals < SEAM_REQUESTS;)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	engine_sleep_seam = NULL;
	REQUIRE(same_events(&solo[0], &traces[0]) &&
		same_events(&solo[SEAM_SLOT], &traces[SEAM_SLOT]));
	puts("a request between the engine's looks and its sleep: read");
}
#endif

/* A prompt cancelled with an image in the air ends at once; whoever asks for the idle cards, and the same prompt again
 * in its slot, wait until that image has landed, and the prompt draws what it draws alone. */
static void images_cancelled_run(const struct trace *solo)
{
	static struct trace traces[SESSIONS];
	struct fixture fixture;
	struct idle_look look = { 0 };
	const struct timespec pause = { 0, DELAY_NS };
	image_looks = IMAGE_LOOKS_LONG;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	for (uint32_t cancelled = 1; cancelled <= SWITCH_VALUES; cancelled++) {
		memset(traces, 0, sizeof(traces));
		atomic_store(&fixture.held_image, cancelled);
		atomic_store(&fixture.is_held, true);
		images_submit(&fixture);
		while (atomic_load(&fixture.encoded) < cancelled)
			REQUIRE(nanosleep(&pause, NULL) == 0);
		REQUIRE(engine_cancel(fixture.engine, IMAGE_SLOT) == STATUS_OK);
		atomic_store(&fixture.is_held, false);
		REQUIRE(take(&fixture, traces) &&
			last_kind(&traces[IMAGE_SLOT]) ==
				GENERATION_EVENT_CANCELLED &&
			traces[IMAGE_SLOT].count == 1u);
		/* the first time nobody comes behind it but a caller of the idle cards */
		if (cancelled == 1u)
			REQUIRE(engine_idle_call(fixture.engine, idle_looks,
						 &look, WAIT_NS) == STATUS_OK &&
				look.calls == 1u &&
				look.looks == IMAGE_LOOKS_LONG);
	}
	/* the images behind it pass sooner */
	const uint64_t before =
		test_host_memory_backend_mark_polls(IMAGE_QUEUE);
	memset(traces, 0, sizeof(traces));
	images_submit(&fixture);
	while (atomic_load(&fixture.encoded) == SWITCH_VALUES)
		REQUIRE(nanosleep(&pause, NULL) == 0);
	const uint64_t landed =
		test_host_memory_backend_mark_polls(IMAGE_QUEUE);
	test_host_memory_backend_set_polls_before_a_mark_passes(IMAGE_QUEUE, 0);
	while (!take(&fixture, traces)) {
	}
	close_fixture(&fixture);
	image_looks = IMAGE_LOOKS;
	printf("images cancelled in the air: %u encoded, the slot's next behind %llu looks\n",
	       fixture.encoded, (unsigned long long)landed);
	REQUIRE(before <= landed &&
		landed >= (uint64_t)SWITCH_VALUES * IMAGE_LOOKS_LONG &&
		fixture.encoded == SWITCH_VALUES + IMAGE_MAX_IMAGES &&
		same_events(solo, &traces[IMAGE_SLOT]));
}

/* An image that fails amid a request, beside a prompt of text: the engine fails, and both prompts end with it. */
static void images_failed_run(void)
{
	static struct trace traces[SESSIONS];
	struct fixture fixture;
	memset(traces, 0, sizeof(traces));
	takes_failures = true;
	open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0, true);
	test_host_memory_backend_fail_launch(IMAGE_QUEUE, IMAGE_FAULT);
	submit_rows(&fixture, IMAGE_SLOT + 1u, prompt, 0, LONG_PROMPT,
		    LONG_LIMIT);
	images_submit(&fixture);
	for (uint32_t finals = 0; finals < IMAGE_PROMPTS;)
		finals += take(&fixture, traces) ? 1u : 0u;
	REQUIRE(engine_failure(fixture.engine) == STATUS_DEVICE_ERROR);
	close_fixture(&fixture);
	takes_failures = false;
	REQUIRE(fixture.encoded == IMAGE_FAULT - 1u &&
		last_kind(&traces[IMAGE_SLOT]) == GENERATION_EVENT_FAILED);
	REQUIRE(test_host_memory_backend_staging_block_count() == 0);
}

/* A prompt of images, encoded on their queue, beside more decoders than a BATCH step takes: it and each decoder keep
 * their solo traces, and no decoder waits for more than one of its chunks. */
static void batch_images_run(const struct trace *solo)
{
	static struct trace alone[SESSIONS], traces[TURNS_MOST_SLOTS];
	const uint32_t decoders = TURNS_TWO_STEPS, first = IMAGE_SLOT + 1u;
	const struct timespec pause = { 0, DELAY_NS };
	struct fixture fixture;
	memset(alone, 0, sizeof(alone));
	memset(traces, 0, sizeof(traces));
	open_fixture(&fixture, true, 0, 0, 0, 1u, 1u, 0, false);
	submit(&fixture, first);
	while (!take(&fixture, alone)) {
	}
	close_fixture(&fixture);
	session_count = first + decoders;
	open_fixture(&fixture, true, PREFILL_ORDER_SHORT_ROWS, 1u, SLICE_ROWS,
		     1u, 1u, 0, false);
	fixture.long_slot = IMAGE_SLOT;
	/* the card waits while the decoders are submitted, and again behind the last one's first draw: none has ended
	 * when the images' prompt is read */
	atomic_store(&fixture.is_held, true);
	submit(&fixture, first);
	while (!atomic_load(&fixture.is_awaiting))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	for (uint32_t slot = first + 1u; slot < session_count; slot++)
		submit(&fixture, slot);
	fixture.holding_slot = session_count - 1u;
	fixture.holding_draw = 1u;
	atomic_store(&fixture.is_held, false);
	while (!atomic_load(&fixture.is_held))
		REQUIRE(nanosleep(&pause, NULL) == 0);
	images_submit(&fixture);
	atomic_store(&fixture.is_held, false);
	for (uint32_t finals = 0; finals < session_count;)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	uint32_t most_waiting = 0;
	for (uint32_t slot = first; slot < session_count; slot++) {
		for (uint32_t event = 0; event < traces[slot].count; event++)
			traces[slot].events[event].request_tag = first + 1u;
		REQUIRE(same_events(&alone[first], &traces[slot]) &&
			fixture.during_prefill[slot] != 0);
		most_waiting = fixture.most_waiting_chunks[slot] >
					       most_waiting ?
				       fixture.most_waiting_chunks[slot] :
				       most_waiting;
	}
	printf("BATCH turns: a prompt of %u images beside %u decoders: a decoder waits for %u chunks at most\n",
	       fixture.encoded, decoders, most_waiting);
	REQUIRE(same_events(solo, &traces[IMAGE_SLOT]) &&
		fixture.encoded == IMAGE_MAX_IMAGES && most_waiting <= 1u);
	session_count = SESSIONS;
}

/* Without image queues, one step in flight: a prompt of images, encoded when the turns' cursor finds its slot, and a
 * prompt of text, submitted together with decoders that each step serves all, or as many as it seats. Every decoder
 * draws while either prompt is read and none reaches its end first, so none of the prompts loses its turn, and each
 * session keeps its solo trace. */
static void image_turns_run(const struct trace *solo)
{
	static const struct image_turns_case {
		uint32_t order, first, cap;
		bool batch, prompt_chunks;
	} cases[] = { { 0, 0, 0, false, true },
		      { 0, 0, SLICE_ROWS, false, true },
		      { PREFILL_ORDER_SHORTEST, 0, 0, false, false },
		      { PREFILL_ORDER_SHORT_ROWS, 1u, SLICE_ROWS, true, false },
		      { PREFILL_ORDER_SHORTEST, 0, 0, true, false } };
	static const uint32_t decoders[] = { AMID_LONG_SLOT,
					     STEP_BATCH_MAXIMUM_SESSIONS - 1u,
					     TURNS_TWO_STEPS };
	const uint32_t case_count = sizeof(cases) / sizeof(cases[0]),
		       size_count = sizeof(decoders) / sizeof(decoders[0]);
	const struct timespec pause = { 0, DELAY_NS };
	static struct trace alone[SESSIONS], traces[TURNS_MOST_SLOTS];
	struct fixture fixture;
	const uint32_t first = IMAGE_SLOT + 1u;
	memset(alone, 0, sizeof(alone));
	for (uint32_t slot = first; slot <= AMID_LONG_SLOT; slot++) {
		open_fixture(&fixture, false, 0, 0, 0, 1u, 1u, 0, true);
		fixture.long_slot = AMID_LONG_SLOT;
		submit(&fixture, slot);
		while (!take(&fixture, alone)) {
		}
		close_fixture(&fixture);
	}
	for (uint32_t run = 0; run < case_count * size_count * SWITCH_VALUES;
	     run++) {
		const struct image_turns_case *const own =
			&cases[run / SWITCH_VALUES / size_count];
		/* the decoders sit on both sides of the text's slot; the prompt that is watched */
		const uint32_t count =
			decoders[run / SWITCH_VALUES % size_count];
		const bool is_text = run % SWITCH_VALUES != 0;
		memset(traces, 0, sizeof(traces));
		session_count = first + count + 1u;
		open_fixture(&fixture, own->batch, own->order, own->first,
			     own->cap, 1u, 1u, 0, own->prompt_chunks);
		fixture.long_slot = is_text ? AMID_LONG_SLOT : IMAGE_SLOT;
		fixture.second_slot = is_text ? IMAGE_SLOT : AMID_LONG_SLOT;
		atomic_store(&fixture.is_held, true);
		submit(&fixture, first);
		while (!atomic_load(&fixture.is_awaiting))
			REQUIRE(nanosleep(&pause, NULL) == 0);
		for (uint32_t slot = first + 1u; slot < session_count; slot++)
			submit(&fixture, slot);
		images_submit(&fixture);
		atomic_store(&fixture.is_held, false);
		for (uint32_t finals = 0; finals < session_count;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
		uint32_t fewest = UINT32_MAX, most = 0;
		for (uint32_t slot = first; slot < session_count; slot++) {
			const uint32_t alike =
				slot == AMID_LONG_SLOT ? AMID_LONG_SLOT : first;
			for (uint32_t event = 0; event < traces[slot].count;
			     event++)
				traces[slot].events[event].request_tag =
					alike + 1u;
			REQUIRE(same_events(&alone[alike], &traces[slot]));
			if (slot == AMID_LONG_SLOT)
				continue;
			const uint32_t drawn = fixture.during_prefill[slot];
			fewest = drawn < fewest ? drawn : fewest;
			most = drawn > most ? drawn : most;
		}
		printf("image turns, %s order%u/first%u/cap%u, %u decoders: %u to %u tokens each while the %s prompt"
		       " is read, drawn at step %u of %u\n",
		       own->batch ? "BATCH" : "THIN", own->order, own->first,
		       own->cap, count, fewest, most,
		       is_text ? "text" : "images",
		       fixture.drawn_steps[fixture.long_slot],
		       fixture.front_steps);
		REQUIRE(same_events(solo, &traces[IMAGE_SLOT]) &&
			fixture.encoded == IMAGE_MAX_IMAGES && fewest != 0 &&
			most < SHORT_LIMIT);
	}
	session_count = SESSIONS;
}

/* Images so small that a session's most resident ones hold fewer rows than a chunk (--image_tokens=64): the prompt
 * with IMAGE_MAX_IMAGES of them, alone and beside a prompt of text, with its own chunks and with shared ones, of 1,024
 * and of 2,048 rows, draws what it draws in steps of CHUNK_ROWS, which every window covers. Its steps end at its
 * window; the other prompt's rows fill a shared chunk past that. */
static void image_windows_run(void)
{
	static struct chat_images images;
	static uint8_t bytes[1];
	static uint16_t patches[IMAGE_RECORD_BYTES / sizeof(uint16_t)];
	static struct trace solo[SESSIONS], traces[SESSIONS];
	static const uint32_t sizes[] = { CROWD_ROWS, MOST_ROWS };
	for (uint32_t row = 0; row < IMAGE_PROMPT; row++)
		image_prompt[row] = row < IMAGE_MAX_IMAGES * IMAGE_STRIDE &&
						    row % IMAGE_STRIDE != 0 ?
					    IMAGE_TOKEN :
					    row % IMAGE_TOKEN;
	images.count = IMAGE_MAX_IMAGES;
	for (uint32_t index = 0; index < IMAGE_MAX_IMAGES; index++)
		images.images[index] = (struct chat_image_input){
			.bytes = bytes,
			.patches = patches,
			.byte_count = sizeof(bytes),
			.plan = { .width = 1u,
				  .height = 1u,
				  .vit_width = 1u,
				  .vit_height = 1u,
				  .token_count = IMAGE_TOKENS,
				  .patch_elements = IMAGE_RECORD_BYTES /
						    sizeof(uint16_t) },
			.token_begin = index * IMAGE_STRIDE + 1u
		};
	struct fixture fixture;
	one_form = true;
	takes_images = true;
	slot_images = &images;
	chunk_rows = CHUNK_ROWS;
	for (uint32_t slot = 0; slot < IMAGE_PROMPTS; slot++) {
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		image_prompts_take(&fixture, slot, 1u, solo);
		close_fixture(&fixture);
		REQUIRE(fixture.most_rows == CHUNK_ROWS &&
			fixture.encoded ==
				(slot == IMAGE_SLOT ? IMAGE_MAX_IMAGES : 0u));
	}
	const uint32_t size_count = sizeof(sizes) / sizeof(sizes[0]);
	const uint32_t runs = IMAGE_PROMPTS * SHARE_MODES * size_count;
	for (uint32_t run = 0; run < SWITCH_VALUES * runs; run++) {
		const uint32_t prompts = 1u + run % IMAGE_PROMPTS;
		const uint32_t mode = run / IMAGE_PROMPTS % SHARE_MODES;
		shared_chunks = mode != 0;
		mixed_chunks = mode + 1u == SHARE_MODES;
		chunk_rows =
			sizes[run / (IMAGE_PROMPTS * SHARE_MODES) % size_count];
		images_queued = run >= runs;
		memset(traces, 0, sizeof(traces));
		open_fixture(&fixture, false, 0, 0, 0, PIPELINE_DEPTH, 1u, 0,
			     true);
		image_prompts_take(&fixture, IMAGE_SLOT, prompts, traces);
		close_fixture(&fixture);
		printf("%u small images, queued=%u, chunks of %u rows, shared=%u, %u prompts:"
		       " at most %u of its rows in a chunk of %u, %u chunks mixed, %u encoded beside a step\n",
		       IMAGE_MAX_IMAGES, images_queued ? 1u : 0u, chunk_rows,
		       mode, prompts, fixture.image_rows, fixture.most_rows,
		       fixture.mixed_steps, fixture.encoded_beside);
		for (uint32_t slot = 0; slot < prompts; slot++)
			REQUIRE(same_events(&solo[slot], &traces[slot]));
		const bool is_shared = shared_chunks && prompts > 1u;
		REQUIRE(fixture.encoded == IMAGE_MAX_IMAGES &&
			fixture.image_rows <= IMAGE_WINDOW_ROWS);
		REQUIRE((fixture.shared_steps != 0) == is_shared &&
			(fixture.image_rows > SLICE_ROWS) == is_shared);
		REQUIRE(prompts == 1u || fixture.most_rows == chunk_rows);
		REQUIRE((fixture.encoded_beside != 0) ==
			(images_queued && prompts > 1u));
	}
	shared_chunks = false;
	mixed_chunks = false;
	chunk_rows = CHUNK_ROWS;
	images_queued = false;
	image_turns_run(&solo[IMAGE_SLOT]);
	chunk_rows = sizes[size_count - 1u];
	images_queued = true;
	images_beside_decoder_run(&solo[IMAGE_SLOT]);
	images_cancelled_run(&solo[IMAGE_SLOT]);
	batch_images_run(&solo[IMAGE_SLOT]);
	wakes_kept_run();
	images_failed_run();
	one_form = false;
	takes_images = false;
	images_queued = false;
	slot_images = NULL;
	chunk_rows = CHUNK_ROWS;
}

/* BATCH with more decoders than a step takes, beside one or two long prompts: a decode round between two chunks is as
 * many steps as give every decoder one, so that no decoder waits for more than one chunk, and each keeps its solo
 * trace; rounds of them behind a chunk where the engine is asked for more. All decoders read the same prompt, so that
 * one solo run stands for each. */
static void batch_turns_run(const struct trace solo[SESSIONS],
			    uint32_t decoders, uint32_t prompts,
			    uint32_t rounds, uint32_t waiters)
{
	static struct trace traces[TURNS_MOST_SLOTS];
	struct fixture fixture;
	memset(traces, 0, sizeof(traces));
	session_count = decoders + prompts;
	REQUIRE(session_count <= TURNS_MOST_SLOTS && prompts != 0 &&
		prompts <= CONCURRENT_PROMPTS);
	open_fixture(&fixture, true, PREFILL_ORDER_SHORT_ROWS, 1u, SLICE_ROWS,
		     1u, rounds, waiters, false);
	fixture.long_slot = decoders;
	fixture.second_slot = prompts > 1u ? decoders + 1u : NO_SLOT;
	uint32_t finals = 0, begun = 0;
	for (uint32_t slot = 0; slot < decoders; slot++)
		submit(&fixture, slot);
	while (begun < decoders) {
		REQUIRE(!take(&fixture, traces));
		begun = 0;
		for (uint32_t slot = 0; slot < decoders; slot++)
			begun += traces[slot].count != 0 ? 1u : 0u;
	}
	for (uint32_t slot = decoders; slot < session_count; slot++)
		submit(&fixture, slot);
	while (finals < session_count)
		finals += take(&fixture, traces) ? 1u : 0u;
	close_fixture(&fixture);
	const uint32_t round_steps =
		(decoders + STEP_BATCH_MAXIMUM_SESSIONS - 1u) /
		STEP_BATCH_MAXIMUM_SESSIONS;
	uint32_t most_waiting = 0;
	for (uint32_t slot = 0; slot < session_count; slot++) {
		const struct trace *const own =
			&solo[slot < decoders ? 0u : LONG_SLOT];
		for (uint32_t event = 0; event < traces[slot].count; event++)
			traces[slot].events[event].request_tag =
				own->events[0].request_tag;
		REQUIRE(same_events(own, &traces[slot]));
		if (slot < decoders) {
			REQUIRE(fixture.during_prefill[slot] != 0);
			most_waiting =
				fixture.most_waiting_chunks[slot] >
						most_waiting ?
					fixture.most_waiting_chunks[slot] :
					most_waiting;
		}
	}
	printf("BATCH turns: %u decoders, %u long prompts, rounds=%u waiters=%u:"
	       " at least %u steps between two chunks, a decoder waits for %u chunks at most\n",
	       decoders, prompts, rounds, waiters, fixture.fewest_chunk_rounds,
	       most_waiting);
	REQUIRE(fixture.most_chunks == 1u && most_waiting <= 1u &&
		fixture.fewest_chunk_rounds != UINT32_MAX &&
		fixture.fewest_chunk_rounds >= rounds * round_steps);
	session_count = SESSIONS;
}

/* Exercise the planner above the driver's BATCH admission limit, without starting a flight.
 * The best donors come last and must displace earlier candidates even when the list is full. */
static void batch_shared_crowd(const struct fixture *fixture)
{
	static struct slot slots[CROWD];
	static struct command_cursor readers[CROWD];
	static struct inference_engine plan;
	struct step_row_record rows[TEST_EXACT_TAIL_MOST_ROWS];
	struct flight forecast = { .rows = rows };
	_Static_assert(CROWD > FLIGHT_MOST_OWNERS,
		       "more candidates than owners");
	plan.description = fixture->description;
	plan.description.session_slot_count = CROWD;
	plan.driver = fixture->driver;
	plan.model = test_engine_model_numbers;
	plan.full_rows = MOST_ROWS;
	plan.slots = slots;
	plan.cursors = readers;
	REQUIRE(pthread_mutex_init(&plan.lock, NULL) == 0);
	for (uint32_t slot = 0; slot < CROWD; slot++) {
		readers[slot].is_ready = true;
		readers[slot].admitted = slot == 0 ? 0 : CROWD - slot;
		readers[slot].command = (struct generation_command_record){
			.session_slot = slot,
			.new_token_ids = prompt + slot,
			.new_token_count = STEP_WIDE_LEAST_ROWS + 1u,
			.generated_token_limit = 1u
		};
	}
	REQUIRE(engine_batch_shared_chunk(&plan, 0, &forecast, true) ==
		TEST_EXACT_TAIL_MOST_ROWS);
	REQUIRE(forecast.owner_count ==
			TEST_EXACT_TAIL_MOST_ROWS / STEP_WIDE_LEAST_ROWS &&
		forecast.owners[0] == 0);
	for (uint32_t turn = 1; turn < forecast.owner_count; turn++)
		REQUIRE(forecast.owners[turn] == CROWD - turn &&
			forecast.taken[turn] == STEP_WIDE_LEAST_ROWS);
	REQUIRE(pthread_mutex_destroy(&plan.lock) == 0);
}

/* The full and trimmed BATCH ladders. The first launch holds the engine while different prompts arrive.
 * Compare token and logit events with the same commands and the same kept prefixes on the plain plan.
 * With a decoder the three other readers are short enough to go before the oldest. */
static void batch_shared_run(uint32_t length, uint32_t kept, bool decoder,
			     bool cancel, uint32_t rows)
{
	const bool trimmed = rows == BATCH_FOUR_ROWS;
	const uint32_t order = length == BATCH_SHORT && !trimmed ?
				       PREFILL_ORDER_SHORTEST :
				       PREFILL_ORDER_SHORT_ROWS;
	const struct timespec pause = { 0, DELAY_NS };
	struct trace plain[BATCH_SLOTS] = { 0 }, joined[BATCH_SLOTS] = { 0 };
	session_count = trimmed || decoder || cancel || kept != 0 ? SESSIONS :
								    BATCH_SLOTS;
	step_rows = rows;
	chunk_rows = MOST_ROWS;
	chat_cone = true;
	uint32_t plain_chunks = 0, plain_steps = 0;
	for (uint32_t mode = 0; mode < SWITCH_VALUES; mode++) {
		struct fixture fixture;
		struct trace *const traces = mode == 0 ? plain : joined;
		shared_chunks = mode != 0;
		open_fixture(&fixture, true, order, 1u, BATCH_CAP, 1u, 1u, 0u,
			     false);
		fixture.second_slot = SECOND_LONG_SLOT;
		if (length == BATCH_SHORT && shared_chunks && !trimmed)
			batch_shared_crowd(&fixture);
		if (kept != 0) {
			for (uint32_t slot = 1; slot < session_count; slot++) {
				submit_rows(&fixture, slot, prompt + slot, 0,
					    kept, 0);
				REQUIRE(take(&fixture, traces));
				traces[slot].count = 0;
			}
		}
		atomic_store(&chunks_run.count, 0);
#if CHECKING_HOOKS_ENABLED
		atomic_store(&chunks_named.count, 0);
		step_expected_seam = chunk_named;
#endif
		atomic_store(&fixture.is_held, true);
		submit_rows(&fixture, 0, prompt, 0, SHORT_PROMPT,
			    decoder ? SHORT_LIMIT : 1u);
		while (!atomic_load(&fixture.is_awaiting))
			REQUIRE(nanosleep(&pause, NULL) == 0);
		for (uint32_t slot = 1; slot < session_count; slot++)
			submit_rows(&fixture, slot, prompt + slot, kept,
				    decoder && slot == SECOND_LONG_SLOT ?
					    LONG_PROMPT - SESSIONS :
					    length,
				    length == BATCH_SHORT ? 1u : LONG_LIMIT);
		atomic_store(&fixture.holds_shared, cancel && shared_chunks);
		atomic_store(&fixture.is_held, false);
		if (cancel && shared_chunks) {
			for (uint32_t poll = 0;
			     !atomic_load(&fixture.shared_waiting); poll++)
				REQUIRE(poll < FOLLOWER_POLLS &&
					nanosleep(&pause, NULL) == 0);
			const uint32_t at = atomic_load(&chunks_run.count) - 1u;
			REQUIRE(chunks_run.chunks[at].last.session_slot ==
				AMID_LONG_SLOT);
			REQUIRE(engine_cancel(fixture.engine, AMID_LONG_SLOT) ==
				STATUS_OK);
			atomic_store(&fixture.holds_shared, false);
		}
		for (uint32_t finals = 0; finals < session_count;)
			finals += take(&fixture, traces) ? 1u : 0u;
		close_fixture(&fixture);
#if CHECKING_HOOKS_ENABLED
		step_expected_seam = NULL;
#endif
		const uint32_t chunks = atomic_load(&chunks_run.count);
		printf("BATCH readers=%u rows=%u enabled=%u length=%u kept=%u decoder=%d"
		       " cancelled=%d chunks=%u shared=%u thin=%u launches=%u\n",
		       session_count - 1u, rows, mode, length, kept, decoder,
		       cancel, chunks, fixture.shared_steps,
		       fixture.shared_thin, fixture.front_steps);
		if (mode == 0) {
			plain_chunks = chunks;
			plain_steps = fixture.front_steps;
			REQUIRE(fixture.shared_steps == 0);
			continue;
		}
		for (uint32_t slot = 0; slot < session_count; slot++)
			REQUIRE(cancel && slot == AMID_LONG_SLOT ?
					last_kind(&joined[slot]) ==
							GENERATION_EVENT_CANCELLED &&
						joined[slot].count == 1u :
					same_events(&plain[slot],
						    &joined[slot]));
		if (length == BATCH_SHORT) {
			REQUIRE(chunks == 0 && fixture.shared_thin != 0 &&
				fixture.front_steps < plain_steps);
			continue;
		}
		REQUIRE(fixture.shared_steps != 0 && fixture.mixed_steps == 0);
		if (decoder) {
			REQUIRE(chunks_run.chunks[0].first.session_slot !=
				SECOND_LONG_SLOT);
			/* The fake clock can exhaust the decoder before the last prompt. */
			REQUIRE(fixture.largest_chunk == BATCH_CAP &&
				fixture.most_chunks == 1u);
			REQUIRE(!engine_is_timed || fixture.during_prefill[0] >=
							    SHARE_ROUNDS_LEAST);
		} else if (!cancel) {
			REQUIRE(chunks < plain_chunks);
#if CHECKING_HOOKS_ENABLED
			REQUIRE(atomic_load(&chunks_named.count) + 1u ==
				chunks);
			for (uint32_t at = 1; at < chunks; at++)
				REQUIRE(memcmp(&chunks_run.chunks[at],
					       &chunks_named.chunks[at - 1u],
					       sizeof(struct chunk_ends)) == 0);
#endif
		}
	}
	shared_chunks = false;
	session_count = SESSIONS;
	step_rows = THIN_ROWS;
	chunk_rows = CHUNK_ROWS;
	chat_cone = false;
}

int main(void)
{
	test_backend = test_host_memory_backend;
	test_backend.staging_retire = test_host_memory_backend.staging_free;
	for (uint32_t row = 0; row < LONG_PROMPT; row++)
		prompt[row] = row % END_TOKEN;
	struct fixture fixture;
	struct trace solo[SESSIONS] = { 0 };
	padded_checkpoint_run(1u, CHUNK_ROWS);
	padded_checkpoint_run(PIPELINE_DEPTH, CHUNK_ROWS - 1u);
	for (uint32_t slot = 0; slot < SESSIONS; slot++) {
		open_fixture(&fixture, false, 0, 0, 0, 1, 1, 0, false);
		submit(&fixture, slot);
		while (!take(&fixture, solo)) {
		}
		close_fixture(&fixture);
	}
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++)
			for (uint32_t order = 0;
			     order <= PREFILL_ORDER_SHORTEST; order++)
				for (uint32_t first = 0; first < SWITCH_VALUES;
				     first++)
					for (uint32_t capped = 0;
					     capped < SWITCH_VALUES; capped++)
						for (uint32_t burst = 0;
						     burst <
						     (capped != 0 ?
							      SWITCH_VALUES :
							      1u);
						     burst++)
							REQUIRE(mixed_run(
								solo,
								batch != 0,
								depth, order,
								first,
								capped != 0 ?
									SLICE_ROWS :
									0u,
								burst != 0 ?
									BURST_ROUNDS :
									1u,
								SHORT_OWNERS, 0,
								prompt_chunks_needed(
									order,
									first)));
	for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST; order++)
		for (uint32_t first = 0; first < SWITCH_VALUES; first++)
			REQUIRE(mixed_run(solo, false, PIPELINE_DEPTH, order,
					  first, SLICE_ROWS, BURST_ROUNDS, 1, 0,
					  prompt_chunks_needed(order, first)));
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t order = 0; order <= PREFILL_ORDER_SHORTEST;
		     order++)
			for (uint32_t first = 0; first < SWITCH_VALUES;
			     first++) {
				REQUIRE(mixed_run(
					solo, batch != 0,
					batch != 0 ? 1u : PIPELINE_DEPTH, order,
					first, SLICE_ROWS, BURST_ROUNDS,
					SHORT_OWNERS, 1,
					prompt_chunks_needed(order, first)));
				if (batch == 0)
					REQUIRE(mixed_run(
						solo, false, PIPELINE_DEPTH,
						order, first, SLICE_ROWS,
						BURST_ROUNDS, 1, 1,
						prompt_chunks_needed(order,
								     first)));
			}
	/* the hazard prompt_chunks_needed names: without reserved prefill a decoders' step takes the prompt's chunk
	 * rows at --prefill_prompt_chunks=0 (a TP split's THIN default before 7 Dec 2026), and the prompt parts from
	 * solo; with a decode cap the chunks' round (13 Dec 2026) gives a prompt's chunks steps of their own, so that
	 * case is printed, not held to part */
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++) {
			REQUIRE(!mixed_run(solo, batch != 0, depth, 0, 0, 0u, 1,
					   SHORT_OWNERS, 0, false));
			(void)mixed_run(solo, batch != 0, depth, 0, 0,
					SLICE_ROWS, 1, SHORT_OWNERS, 0, false);
		}
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++) {
		for (uint32_t swapped = 0; swapped < SWITCH_VALUES; swapped++)
			for (uint32_t phase = 0; phase < SWITCH_VALUES;
			     phase++) {
				const uint32_t decoder =
					swapped != 0 ? LONG_SLOT : 0u;
				guarded_decoder_run(
					batch != 0, 0,
					swapped != 0 ? 0u : LONG_SLOT, &decoder,
					1u, WARM_TOKENS + phase);
			}
		for (uint32_t order = 0;
		     order <= (batch != 0 ? PREFILL_ORDER_SERIAL_TIES :
					    PREFILL_ORDER_SHORTEST);
		     order++)
			guarded_decoder_run(batch != 0, order, AMID_LONG_SLOT,
					    amid_decoders,
					    sizeof(amid_decoders) /
						    sizeof(amid_decoders[0]),
					    WARM_TOKENS);
	}
	for (uint32_t depth = 1; depth <= PIPELINE_DEPTH; depth++)
		for (uint32_t capped = 0; capped < SWITCH_VALUES; capped++) {
			/* --prefill_prompt_chunks is 0 or 1 (cli_options.c; above 1 the engine refuses): both */
			for (uint32_t chunked = 0; chunked < SWITCH_VALUES;
			     chunked++) {
				concurrent_prompts_run(
					depth, 0, capped != 0 ? SLICE_ROWS : 0u,
					chunked != 0);
				concurrent_prompts_run(
					depth, PREFILL_ORDER_SHORTEST,
					capped != 0 ? SLICE_ROWS : 0u,
					chunked != 0);
			}
		}
	for (uint32_t depth = 1; depth <= PIPELINE_DEPTH; depth++) {
		form_changes_run(depth, false);
		form_sides_run(depth);
	}
	form_changes_run(PIPELINE_DEPTH, true);
	form_void_run();
	static const uint32_t turns_decoders[] = {
		STEP_BATCH_MAXIMUM_SESSIONS, STEP_BATCH_MAXIMUM_SESSIONS + 1u,
		TURNS_TWO_STEPS, TURNS_MOST_SLOTS - CONCURRENT_PROMPTS
	};
	for (uint32_t index = 0;
	     index < sizeof(turns_decoders) / sizeof(turns_decoders[0]);
	     index++)
		for (uint32_t prompts = 1; prompts <= CONCURRENT_PROMPTS;
		     prompts++)
			for (uint32_t waiters = 0; waiters < SWITCH_VALUES;
			     waiters++)
				batch_turns_run(solo, turns_decoders[index],
						prompts, 1u, waiters);
	batch_turns_run(solo, TURNS_TWO_STEPS, 1u, BURST_ROUNDS, 0);
	lead_prompts_run();
	mixed_turns_run(CHUNK_ROWS, TURNS_FEW_TOKENS, false);
	mixed_turns_run(TURNS_NARROW_ROWS, TURNS_LEAD_TOKENS, true);
	mixed_turns_run(TURNS_NARROW_ROWS, TURNS_LIKE_TOKENS, false);
	chat_turns_run();
	shared_chunks_run();
	mixed_chunks_run();
	mixed_first_run();
	mixed_follower_run();
	shared_bound_run();
	shared_order_refused();
	image_windows_run();
	shared_crowd_run();
	lane_runs(solo);
	lane_turns_run(solo);
	for (uint32_t queued = 0; queued < SWITCH_VALUES; queued++) {
		prompts_together_run(solo, queued != 0);
		later_prompts_run(queued != 0);
	}
	for (enum follower follower = FOLLOWER_NONE; follower < FOLLOWERS;
	     follower++)
		prompt_ends_run(solo, follower);
	batch_shared_run(BATCH_SHORT, 0, false, false, BATCH_FOUR_ROWS);
	batch_shared_run(BATCH_SHORT, 0, false, false, BATCH_ROWS);
	batch_shared_run(BATCH_LONG, 0, false, false, BATCH_ROWS);
	batch_shared_run(BATCH_LONG, 0, false, true, BATCH_ROWS);
	batch_shared_run(LONG_PROMPT - SESSIONS, TEST_EXACT_TAIL_ROWS, false,
			 false, BATCH_ROWS);
	share_runs(solo);
#if CHECKING_HOOKS_ENABLED
	request_before_sleep_run(solo);
	named_chunks_run(solo);
#endif
	for (uint32_t batch = 0; batch < SWITCH_VALUES; batch++)
		for (uint32_t depth = 1;
		     depth <= (batch != 0 ? 1u : PIPELINE_DEPTH); depth++) {
			kept_prefixes_run(batch != 0, depth,
					  STEP_WIDE_LEAST_ROWS);
			kept_prefixes_run(batch != 0, depth, 0);
		}
	puts("prefill_interleave_test: solo token/logit events preserved (a row's bits its program's forms) and "
	     "decoders progress in all orders");
	return 0;
}
