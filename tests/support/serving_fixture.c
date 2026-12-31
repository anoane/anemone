/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * serving_fixture.c: the engine and the tables of serving_fixture.h. Test support: no part of the engine.
 */
#include "serving_fixture.h"

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine/backend/fill_records.h"
#include "engine/input/image/request_images.h"
#include "engine/runtime/scheduler/scheduler_stats.h"
#include "support/test_geometry.h"
#include "support/test_pretokenizer.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_images.h"
#include "models/model_encoder.h"
#include "support/step_model_numbers.h"
#include "support/engine_model_numbers.h"
#include "engine/input/tokenizer/tokenizer.h"
#include "arena_runs.h"
#include "host_memory_backend.h"
#include "engine/library/prepare_checks.h"
#include "stats_tables.h"

#define METRICS_PUBLICATION_TRIES 100u
#define METRICS_PUBLICATION_PAUSE_NS 1000000L
#define PROGRAMS 2u
#define SLABS 2u /* of a wide shared step */
#define SLAB_PROGRAMS                                        \
	(SHARED_STEP_MOST_USERS - SHARED_SLABS_LEAST_USERS + \
	 1u) /* a shared step's of two slabs, for three and four sessions */
#define SURE_LOGIT 10.0f /* of a draft that is all but certain */
#define MOST_PROGRAMS                             \
	(PROGRAMS + SHARED_STEP_MOST_USERS - 1u + \
	 SLAB_PROGRAMS) /* and those of several drafting sessions */
#define CARDS 2u /* in the interleaved programs: card 0 visited twice */
#define TARGET_SEGMENTS 3u /* of the interleaved programs */
#define QUEUES 2u /* a card's steps, and a decode lane's */
#define SEGMENTS (TARGET_SEGMENTS + 1u) /* optional device draft on card 0 */
#define SESSION_RANGES 3u
#define DRAFT_RANGE_IDENTITY 160u /* first draft ring: 4 * layer 40 */
#define HAND_OFFS 2u
#define CHECKPOINT_OFFSET \
	(STATE_OFFSET + TEST_SERVING_SLOT_ROOM * TEST_SERVING_STATE_POSITIONS)
#define CHECKPOINT_ROWS (TEST_MODEL_WINDOW - 1u)
#define DRAFT_STATE_OFFSET \
	(CHECKPOINT_OFFSET + TEST_SERVING_SLOT_ROOM * CHECKPOINT_ROWS)
#define ARENA_BYTES           \
	(DRAFT_STATE_OFFSET + \
	 TEST_SERVING_SLOT_ROOM * TEST_SERVING_STATE_POSITIONS)
/* test_serving_set_pool's growing range: past the other areas from a granule's start, a token's unit a 64 KiB, a slot
 * PROGRAM_POOL_LEAST_GROWING_BYTES or more (so that the pool grows it), on card 0 alone. The function model writes each
 * row's token in its unit and, before it draws, reads every earlier one back; a granule no slot holds any more is
 * overwritten */
#define POOL_ALIGNMENT (2ull << 20u)
#define POOL_OFFSET                                                           \
	((LANE_AREAS + STATE_OFFSET + POOL_ALIGNMENT - 1u) / POOL_ALIGNMENT * \
	 POOL_ALIGNMENT)
#define POOL_UNIT_BYTES 65536u
#define POOL_RANGE_IDENTITY 1u
/* card 0's granules the counting backend tracks */
#define POOL_GRANULES_MOST ARENA_RUNS_GRANULES
#define STEP_OFFSET 0u
#define SESSION_OFFSET 1024u
#define RESULT_OFFSET \
	2560u /* behind the room's sessions: SESSION_OFFSET + 72 x STEP_SESSION_BYTES (2,464) */
#define ROUND_GAP_BYTES \
	256u /* target result's reserved block before the round */
#define ROUND_OFFSET (RESULT_OFFSET + ROUND_GAP_BYTES)
#define ECHO_OFFSET \
	6656u /* past forty rounds, per row: its token plus its position, card 0's then card 1's */
#define BACK_OFFSET 8192u /* card 0's: what card 1 handed back */
#define STATE_OFFSET \
	32768u /* a byte a position: the token the model read there */
#define LOGITS_OFFSET TEST_SERVING_LOGITS_OFFSET
_Static_assert(LOGITS_OFFSET + (uint64_t)TEST_SERVING_MOST_ROWS *
				       TEST_SERVING_VOCABULARY *
				       sizeof(float) <=
		       STATE_OFFSET,
	       "the logits fit before the state");
/* test_serving_set_pairs: the program behind the others, which keeps a round a slot */
#define PAIR_ROUNDS 2u
#define PAIR_MOST_SLOTS ((ECHO_OFFSET - ROUND_OFFSET) / STEP_ROUND_BYTES)
_Static_assert(SESSION_OFFSET + TEST_SERVING_SLOT_ROOM * STEP_SESSION_BYTES <=
			       RESULT_OFFSET &&
		       ROUND_OFFSET + STEP_ROUND_BYTES <= ECHO_OFFSET,
	       "the room's sessions and the round fit before the next areas");
/* test_serving_set_lane's copy of every area before the state, behind the arena: aligned as the areas themselves, the
 * draft's round among them */
#define LANE_ALIGNMENT 256ull
#define LANE_AREAS \
	((ARENA_BYTES + LANE_ALIGNMENT - 1u) / LANE_ALIGNMENT * LANE_ALIGNMENT)
#define WAIT_LIMIT 1000000000ull
#define LOOK_NANOSECONDS 1000000ll
#define EVENT_LIMIT 10000000000ull
#define ROUND_LIMIT \
	300000000ull /* below WAIT_LIMIT: the held step's pipeline fails after that */
#define NANOSECONDS_PER_SECOND 1000000000ull
#define ADDED_TOKENS 3u
#define EXTRA_TOKEN_BYTES "\x98\x80r\xf0"
#define EXTRA_TOKEN_COUNT 4u
#define TARGET_LAUNCHES 2u /* with a front: its launch, then the model's */
#define LAUNCHES \
	(TARGET_LAUNCHES + 1u) /* optional device draft behind the target */
#define FRONT_VALUE 1u /* the fill record's value of a front's launch */
#define ECHO_VALUE \
	2u /* card 0's first visit: each row's token plus position to ECHO */
#define PASS_VALUE 3u /* card 1: holds ECHO to its own rows, adds one */
#define DRAFT_VALUE 4u /* the device draft's segment */
#define DRAFT_PAIR_VALUE \
	6u /* and that of two sessions, a round a slot (test_serving_set_pairs) */
#define ENCODE_VALUE 5u /* a turn of an image */
/* test_serving_set_images', which runs one card's programs: a slot's record and an image's patches where the
 * interleaved ones have ECHO */
#define IMAGES_OFFSET ECHO_OFFSET
#define IMAGE_RECORD_BYTES 16u
#define IMAGE_ROWS_MOST 64u /* a slot's window */
#define IMAGE_TURNS_MOST 64u
_Static_assert(IMAGES_OFFSET + TEST_SERVING_SLOT_ROOM * IMAGE_RECORD_BYTES <=
		       BACK_OFFSET,
	       "the slots' records fit before the next area");
#define REASONING_END "</think>"
#define REASONING_BEGIN "<think>"
#define END_TEXT "<END>"
#define BYTE_VALUES 256u
#define HASH_MULTIPLIER 0x9E3779B97F4A7C15ull /* the function model's mixing */
#define HASH_SHIFT 29u
#define DRAW_SHIFT 32u /* a draw reads the hash's high half */
#define NGRAM_MOST 4u /* the drafter's n-grams (cli_options.c's defaults) */
#define NGRAM_LEAST 2u

static struct device_card *cards[CARDS], *lane_cards[CARDS];
static struct kernel_launch launches[MOST_PROGRAMS][CARDS][LAUNCHES];
static struct segment_record segments[MOST_PROGRAMS][SEGMENTS];
static uint32_t cone_rows; /* test_serving_set_cone's, for the next open */
static uint32_t
	cone_margin; /* test_serving_set_cone_margin's, for the next open */
static bool interleaved; /* test_serving_set_interleaved's, for the next open */
static _Atomic uint32_t numberless_position =
	UINT32_MAX; /* a row that draws there leaves no number */
static _Atomic uint32_t numberless_rest =
	UINT32_MAX; /* there, no column but the drawn token's is one */
static _Atomic uint32_t fault_position =
	UINT32_MAX; /* the model faults on a row there */
static atomic_bool holds_failing_step; /* test_serving_hold_failing_step's */
static _Atomic uint32_t held_position =
	UINT32_MAX; /* test_serving_hold_behind's, until a row there has run */
static atomic_bool steps_held; /* since the step before the one that faults */
static atomic_bool failing_step_queued;
/* test_serving_hold_round's: the queue, the first step's place and sequence, the second's place */
static atomic_bool round_on_lane, round_held, round_released, round_followed,
	round_faults;
static _Atomic uint32_t round_from = UINT32_MAX, round_place = UINT32_MAX;
static _Atomic uint64_t round_sequence;
static atomic_uint round_order;
static atomic_bool fault_hangs; /* its card answers nothing from then on */
static atomic_bool queue_hangs[QUEUES]; /* the card's, and the lane's */
static _Atomic uint32_t drops_beside_hang;
static uint32_t image_turns; /* test_serving_set_images's, for the next open */
static struct kernel_launch image_launches[IMAGE_TURNS_MOST];
static uint32_t image_launch_count; /* the open encoder's */
static atomic_bool image_began;
static _Atomic uint64_t rows_seen;
static _Atomic uint64_t front_rows_seen;
static struct program_card_record program_cards[MOST_PROGRAMS][CARDS];
/* card 0's rows to card 1 behind its first visit, card 1's back to card 0 behind its one */
static const struct hand_off_record hand_offs[HAND_OFFS] = {
	{ ECHO_OFFSET, ECHO_OFFSET, 0, sizeof(uint64_t), 0, 0, 1, 0, 0 },
	{ ECHO_OFFSET, BACK_OFFSET, 0, sizeof(uint64_t), 0, 1, 0, 1, 0 }
};
static struct execution_program programs[MOST_PROGRAMS];
static const struct execution_program *pointers[MOST_PROGRAMS];
static struct program_card_record lane_program_cards[MOST_PROGRAMS][CARDS];
static struct hand_off_record lane_hand_offs[HAND_OFFS];
static struct execution_program lane_programs[MOST_PROGRAMS];
static const struct execution_program *lane_pointers[MOST_PROGRAMS];
static uint32_t lane_beside; /* test_serving_set_lane's, for the next open */
static struct session_range session_ranges
	[SESSION_RANGES]; /* target state, the optional pool range, the optional draft ring: by identity */
static struct window_checkpoint checkpoint_range;
static struct step_driver *driver;
static struct inference_engine *engine;
static bool metrics_enabled;
static const uint32_t *const
	*model_scripts; /* set before the engine's thread starts */
static uint32_t model_script_count;
static uint32_t script_cursor; /* the stepping thread's alone */
static int32_t last_position =
	-1; /* the last step's last row: the stepping thread's */
static _Atomic uint64_t step_delay_nanoseconds;
static _Atomic uint32_t tail_delay_draws =
	UINT32_MAX; /* script draws before the slow tail */
static _Atomic uint64_t tail_delay_nanoseconds;
static _Atomic uint64_t steps;
static _Atomic uint32_t tokens_read[TEST_SERVING_STATE_POSITIONS]; /* slot 0's */
static uint32_t slot_count = 1, pipeline_depth = 1,
		engine_rows = TEST_SERVING_ROWS,
		draft_positions; /* of the next open */
static bool is_reasoning_model, is_sampling_model;
static bool row_logits_given = true, row_logits_on_flag;
static const uint32_t *reasoning_script;
static uint32_t reasoning_script_count,
	reasoning_offsets[TEST_SERVING_SLOT_ROOM];
static bool is_function_model; /* set before an open, read by the card's thread */
static uint32_t copy_period;
static uint32_t function_end_position = UINT32_MAX;
static uint32_t ring_positions = TEST_SERVING_STATE_POSITIONS,
		model_window = TEST_SERVING_WINDOW;
static bool device_draft;
/* test_serving_set_pool's, for the next open; the open's arena (ARENA_BYTES, with a pool its range too); card 0's
 * holds a granule; the host memory backend with those holds counted */
static uint64_t pool_granule_bytes, pool_budget_bytes;
static _Atomic uint64_t pool_foreign; /* test_serving_set_pool_foreign's */
static uint32_t pool_ahead_tokens, pool_flush_tokens;
static uint64_t arena_bytes = ARENA_BYTES;
static uint32_t pool_hold_counts[POOL_GRANULES_MOST];
static struct arena_runs pool_runs;
static uint64_t pool_stride = PROGRAM_POOL_LEAST_GROWING_BYTES; /* a slot's */
/* card 0's holds now and the most at once since the open */
static uint64_t pool_holds_now, pool_holds_peak, pool_holds_taken;
static atomic_uint holds_behind_failure;
/* card 0's, once a step ran: set by its worker, read by the scheduler */
static unsigned char *_Atomic pool_arena;
static uint32_t
	pool_growth, /* test_serving_set_pool_growth's, for the next open */
	file_limit_ms; /* test_serving_set_file_limit's */
/* the host memory backend's, a held round's steps waited for and, with a pool, its holds counted */
static struct backend_operations model_backend;
static uint32_t device_block = TEST_MODEL_DRAFT_BLOCK;
static uint32_t device_rejected_position = TEST_MODEL_DRAFT_BLOCK;
static uint32_t device_low_confidence = STEP_DRAFT_MOST;
static bool device_wrong_round;
static uint32_t configured_prefill_first, configured_prefill_order,
	configured_prefill_order_wait;
static const struct draft_policy_record *configured_policy;
static uint32_t configured_lookup_min;
static uint32_t configured_learned_acceptance;
static uint32_t configured_session_acceptance;
static uint32_t configured_start_economic;
static uint32_t configured_lone_fixed;
static uint32_t configured_lone_rounds;
static uint32_t configured_round_steps, configured_sampled_block;
static uint32_t configured_ignore_eos;
#define TARGET_ROWS (SLABS * TEST_SERVING_MOST_ROWS)
#define TARGET_VIEW_BYTES \
	(STEP_BLOCK_BYTES_VALUE + TEST_SERVING_MOST_ROWS * STEP_ROW_BYTES_VALUE)
#define TARGET_VIEW_OFFSET 512u
static const struct step_view target_views[] = {
	{ TARGET_VIEW_OFFSET, 0, TEST_SERVING_MOST_ROWS },
	{ TARGET_VIEW_OFFSET + TARGET_VIEW_BYTES, TEST_SERVING_MOST_ROWS,
	  TEST_SERVING_MOST_ROWS }
};
static const struct step_view lane_views[] = {
	{ LANE_AREAS + TARGET_VIEW_OFFSET, 0, TEST_SERVING_MOST_ROWS },
	{ LANE_AREAS + TARGET_VIEW_OFFSET + TARGET_VIEW_BYTES,
	  TEST_SERVING_MOST_ROWS, TEST_SERVING_MOST_ROWS }
};
static bool two_slabs, bad_slab;
void test_serving_set_two_slabs(bool enabled, bool bad_header)
{
	two_slabs = enabled;
	bad_slab = bad_header;
}
static uint32_t pair_width = PAIR_ROUNDS;
static uint32_t configured_pair_users, configured_lane_pair_users,
	configured_lane_pair_steps, configured_lane_more_steps_from;
static enum test_serving_pairs configured_pairs;
static uint64_t configured_weights = TEST_SERVING_WEIGHTS;
static uint64_t configured_arithmetic;
static uint64_t configured_encoder;
static _Atomic uint64_t device_rounds, device_short_rounds, lane_pair_steps;
static _Atomic uint32_t device_rejections;
static _Atomic uint32_t asking_slots,
	whole_slots; /* test_serving_drafting_slots */
static uint32_t *
	trace_slots; /* test_serving_set_trace's: the card thread's while an engine runs */
static uint32_t trace_capacity;
static _Atomic uint32_t trace_count;

/* The function model's draw for a row at position of a session with this state and these settings (the header). */
static uint32_t function_drawn(const unsigned char *state,
			       const struct step_session *settings,
			       uint32_t position)
{
	if (position == function_end_position) {
		return TEST_SERVING_END_TOKEN;
	}
	if (copy_period != 0) {
		return position + 1u >= copy_period ?
			       state[(position + 1u - copy_period) %
				     ring_positions] :
			       0u;
	}
	uint64_t hash = ((settings->temperature > 0.0f ?
				  step_session_seed(settings) + 1u :
				  0u) ^
			 position) *
			HASH_MULTIPLIER;
	for (uint32_t back = 0; back < model_window; back++) {
		hash = (hash ^
			(position >= back ?
				 state[(position - back) % ring_positions] :
				 0u)) *
		       HASH_MULTIPLIER;
		hash ^= hash >> HASH_SHIFT;
	}
	const uint32_t drawn = (uint32_t)(hash >> DRAW_SHIFT);
	return drawn % TEST_SERVING_END_ODDS == 0 ?
		       TEST_SERVING_END_TOKEN :
		       drawn / TEST_SERVING_END_ODDS % BYTE_VALUES;
}

/* The interleaved programs' rows at offset: each row's token plus its position plus added, written where writes,
 * else held to the bytes there: false where a visit reads what another step's visit wrote. */
static bool echo_rows(const struct step_block *block, unsigned char *arena,
		      uint64_t offset, uint64_t added, bool writes)
{
	bool holds = true;
	for (uint32_t row = 0; row < block->row_count; row++) {
		struct step_row_record step_row;
		uint64_t value = 0;
		memcpy(&step_row,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)row * STEP_ROW_BYTES_VALUE,
		       sizeof(step_row));
		memcpy(&value, arena + offset + (size_t)row * sizeof(value),
		       sizeof(value));
		const uint64_t expected = (uint64_t)step_row.token_id +
					  (uint64_t)step_row.position + added;
		holds = holds && (writes || value == expected);
		if (writes) {
			memcpy(arena + offset + (size_t)row * sizeof(expected),
			       &expected, sizeof(expected));
		}
	}
	return holds;
}

/* A device stand-in: keyed match from the target's results, then function-model proposals from that accepted anchor.
 * Its persistent ring is separate from the target's and is carried by snapshots, as the real draft's rings are. */
static bool device_rounds_written(const struct step_block *block,
				  unsigned char *arena, unsigned char *memory,
				  bool is_pair)
{
	uint32_t written = 0, before = 0; /* the first round's place */
	struct step_row_record rows[TARGET_ROWS];
	struct step_row_result results[TARGET_ROWS];
	unsigned char state[TEST_SERVING_STATE_POSITIONS];
	memcpy(rows, arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE,
	       block->row_count * sizeof(*rows));
	for (uint32_t r = 0; r < block->row_count; r++)
		memcpy(results + r,
		       arena + RESULT_OFFSET + STEP_RESULT_BYTES +
			       (size_t)r * STEP_ROW_RESULT_BYTES +
			       (r >= TEST_SERVING_MOST_ROWS ?
					STEP_RESULT_BYTES :
					0u),
		       sizeof(*results));
	for (uint32_t anchor = 0; anchor < block->row_count; anchor++) {
		if ((rows[anchor].flags & STEP_ROW_DRAFTS) == 0) {
			continue;
		}
		const uint32_t slot = rows[anchor].session_slot,
			       asked = STEP_ROW_DRAFT_POSITIONS(
				       rows[anchor].flags),
			       block_positions = asked != 0 ? asked :
							      device_block;
		if (asked != 0)
			atomic_fetch_add(&device_short_rounds, 1u);
		/* The diagnostic masks report only the first word of slots. */
		if (slot < sizeof(uint32_t) * CHAR_BIT)
			atomic_fetch_or(asked != 0 ? &asking_slots :
						     &whole_slots,
					1u << slot);
		uint32_t emitted = 1, proposed = 0;
		while (anchor + proposed + 1u < block->row_count &&
		       rows[anchor + proposed + 1u].session_slot == slot &&
		       (rows[anchor + proposed + 1u].flags &
			STEP_ROW_PROPOSED) != 0) {
			proposed++;
		}
		while (emitted <= proposed &&
		       results[anchor + emitted - 1u].token_id !=
			       (int32_t)TEST_SERVING_END_TOKEN &&
		       results[anchor + emitted - 1u].token_id ==
			       rows[anchor + emitted].token_id) {
			emitted++;
		}
		if (emitted <= proposed &&
		    results[anchor + emitted - 1u].token_id !=
			    (int32_t)TEST_SERVING_END_TOKEN) {
			atomic_fetch_or(&device_rejections,
					1u << (emitted - 1u));
		}
		emitted = device_wrong_round && proposed != 0 ?
				  (emitted == 1u ? TARGET_LAUNCHES : 1u) :
				  emitted;
		struct step_round round = {
			.sequence = block->sequence,
			.session_slot = slot,
			.emitted_count = emitted,
			.anchor_position =
				rows[anchor].position + (int32_t)emitted,
			.anchor_token = results[anchor + emitted - 1u].token_id,
			.proposal_count = block_positions
		};
		struct step_session settings;
		memcpy(&settings,
		       arena + SESSION_OFFSET +
			       (size_t)slot * STEP_SESSION_BYTES,
		       sizeof(settings));
		memcpy(state,
		       memory + STATE_OFFSET +
			       (size_t)slot * TEST_SERVING_STATE_POSITIONS,
		       sizeof(state));
		uint32_t token = (uint32_t)round.anchor_token;
		for (uint32_t position = 0; position < block_positions;
		     position++) {
			const uint32_t absolute =
				(uint32_t)round.anchor_position + position;
			state[absolute % ring_positions] = (unsigned char)token;
			memory[DRAFT_STATE_OFFSET +
			       (size_t)slot * TEST_SERVING_STATE_POSITIONS +
			       absolute % ring_positions] =
				(unsigned char)token;
			token = function_drawn(state, &settings, absolute);
			token = position == device_rejected_position ?
					(token + 1u) % BYTE_VALUES :
					token;
			round.proposals[position] = (int32_t)token;
			round.confidence_logits[position] =
				two_slabs			  ? SURE_LOGIT :
				position == device_low_confidence ? -1.0f :
								    1.0f;
		}
		memcpy(arena + ROUND_OFFSET +
			       (is_pair ? slot : 0u) * sizeof(round),
		       &round, sizeof(round));
		atomic_fetch_add(&device_rounds, 1u);
		if (is_pair && written != 0 &&
		    configured_pairs == TEST_SERVING_PAIRS_SWAPPED) {
			memcpy(arena + ROUND_OFFSET + slot * sizeof(round),
			       arena + ROUND_OFFSET + before * sizeof(round),
			       sizeof(round));
			memcpy(arena + ROUND_OFFSET + before * sizeof(round),
			       &round, sizeof(round));
		}
		before = slot;
		written++;
	}
	return is_pair ? written >= PAIR_ROUNDS && written <= pair_width :
			 written == 1u;
}

/* A row's token into its unit of the pool range; whether every earlier unit still holds its token, as state has it. */
static bool pool_units_hold(unsigned char *arena, const unsigned char *state,
			    uint32_t slot, uint32_t position)
{
	unsigned char *const units =
		arena + POOL_OFFSET + (size_t)slot * pool_stride;
	units[(size_t)position * POOL_UNIT_BYTES] =
		state[position % ring_positions];
	bool holds = true;
	for (uint32_t earlier = 0; earlier < position; earlier++)
		holds = holds && units[(size_t)earlier * POOL_UNIT_BYTES] ==
					 state[earlier % ring_positions];
	return holds;
}

/* Whether the event comes within the limit. */
static bool is_seen(const atomic_bool *event, uint64_t limit)
{
	const struct timespec look = { .tv_nsec = LOOK_NANOSECONDS };
	for (uint64_t waited = 0; !atomic_load(event) && waited < limit;
	     waited += LOOK_NANOSECONDS)
		(void)nanosleep(&look, NULL);
	return atomic_load(event);
}

/* A step neither begins its time on the card nor ends it while the steps are held. */
static void held_steps_awaited(void)
{
	const struct timespec look = { .tv_nsec = LOOK_NANOSECONDS };
	while (atomic_load(&steps_held))
		(void)nanosleep(&look, NULL);
}

/* The step whose launch comes next on that queue of card 0, for test_serving_hold_round. Called with the backend open:
 * the other queue goes on. A step that begins with a refused draft begins no round. */
static void round_step_held(bool on_lane)
{
	const unsigned char *const memory =
		test_host_memory_backend_arena_of(cards[0]);
	const unsigned char *const arena = memory + (on_lane ? LANE_AREAS : 0u);
	struct step_block block;
	struct step_row_record first;
	struct step_session settings;
	memcpy(&block, arena + STEP_OFFSET, sizeof(block));
	memcpy(&first, arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE,
	       sizeof(first));
	memcpy(&settings, arena + SESSION_OFFSET, sizeof(settings));
	const uint64_t sequence = atomic_load(&round_sequence);
	if (first.session_slot != 0 || sequence == block.sequence ||
	    (uint32_t)first.position < atomic_load(&round_from))
		return;
	if (sequence == 0 && function_drawn(memory + STATE_OFFSET, &settings,
					    (uint32_t)first.position - 1u) !=
				     (uint32_t)first.token_id)
		return;
	if (sequence == 0) {
		atomic_store(&round_sequence, block.sequence);
		atomic_store(&round_held, true);
		(void)is_seen(&round_released, EVENT_LIMIT);
		return;
	}
	atomic_store(&round_from, UINT32_MAX);
	atomic_store(&round_place, (uint32_t)first.position);
	atomic_store(&round_order, is_seen(&round_followed, ROUND_LIMIT) ?
					   TEST_SERVING_ORDER_PASSED :
					   TEST_SERVING_ORDER_ALONE);
	if (atomic_load(&round_faults))
		atomic_store(&fault_position, (uint32_t)first.position);
}

MUST_CHECK static result_status
model_launch_run(struct device_card *queue,
		 const struct kernel_launch *kernel_launches, uint32_t count)
{
	const bool on_lane = queue == lane_cards[0];
	if ((on_lane || queue == cards[0]) &&
	    atomic_load(&round_from) != UINT32_MAX &&
	    on_lane == atomic_load(&round_on_lane))
		round_step_held(on_lane);
	return test_host_memory_backend.launch_run(queue, kernel_launches,
						   count);
}

static bool model_stand_in(const struct kernel_launch *launch,
			   uint32_t card_index, unsigned char *memory,
			   uint64_t arena_byte_count, void *context)
{
	/* a step's areas are its queue's, the sessions' states the card's */
	unsigned char *const arena =
		memory + (card_index >= TEST_HOST_MEMORY_BACKEND_LANE(0u) ?
				  LANE_AREAS :
				  0u);
	/* the script's cursor is one thread's: with a lane two run the model, which is then the function model */
	const bool is_scripted = lane_beside == 0;
	bool precedes_fault = false, is_held_behind = false;
	struct step_block block;
	struct step_session settings;
	struct step_row_record first;
	struct fill_record record;
	memcpy(&record, launch->argument, sizeof(record));
	if (record.value == ENCODE_VALUE) {
		if (!atomic_load(&image_began)) {
			atomic_store(&steps_held, true);
			atomic_store(&image_began, true);
		}
		held_steps_awaited();
		return true;
	}
	const uint64_t delay = atomic_load(&step_delay_nanoseconds);
	const struct timespec pause = {
		(time_t)(delay / NANOSECONDS_PER_SECOND),
		(long)(delay % NANOSECONDS_PER_SECOND)
	};
	(void)context;
	held_steps_awaited();
	if (delay != 0 && nanosleep(&pause, NULL) != 0) {
		return false;
	}
	held_steps_awaited();
	atomic_store(&pool_arena, memory);
	memcpy(&block, arena + STEP_OFFSET, sizeof(block));
	memcpy(&settings, arena + SESSION_OFFSET, sizeof(settings));
	memcpy(&first, arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE,
	       sizeof(first));
	if (arena_byte_count != arena_bytes || block.row_count == 0 ||
	    block.row_count > (two_slabs ? TARGET_ROWS : engine_rows) ||
	    model_script_count == 0) {
		return false;
	}
	if (record.value == DRAFT_VALUE || record.value == DRAFT_PAIR_VALUE) {
		if (record.value == DRAFT_PAIR_VALUE &&
		    card_index >= TEST_HOST_MEMORY_BACKEND_LANE(0u))
			atomic_fetch_add(&lane_pair_steps, 1u);
		return device_rounds_written(&block, arena, memory,
					     record.value == DRAFT_PAIR_VALUE);
	}
	if (record.value == ECHO_VALUE ||
	    record.value ==
		    PASS_VALUE) { /* card 0 puts, card 1 holds and adds */
		return record.value == ECHO_VALUE ?
			       echo_rows(&block, arena, ECHO_OFFSET, 0, true) :
			       echo_rows(&block, arena, ECHO_OFFSET, 0,
					 false) &&
				       echo_rows(&block, arena, ECHO_OFFSET, 1u,
						 true);
	}
	if (interleaved && !echo_rows(&block, arena, BACK_OFFSET, 1u, false)) {
		return false; /* card 0's visit again: card 1's rows of its step */
	}
	const uint32_t *const script =
		model_scripts[step_session_seed(&settings) % model_script_count];
	const struct step_result answer = { .sequence = block.sequence,
					    .row_count = block.row_count };
	const bool is_front = record.value == FRONT_VALUE;
	if (is_scripted &&
	    (is_front ||
	     cone_rows ==
		     0)) { /* a step's first launch: a command begins where a step goes back, at 0 or
                                         * behind a kept prefix of the session */
		script_cursor = first.position == 0 || first.position <=
							       last_position ?
					0 :
					script_cursor;
		struct step_row_record last;
		memcpy(&last,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)(block.row_count - 1u) *
				       STEP_ROW_BYTES_VALUE,
		       sizeof(last));
		last_position = last.position;
	}
	const struct timespec tail_pause = {
		(time_t)(atomic_load(&tail_delay_nanoseconds) /
			 NANOSECONDS_PER_SECOND),
		(long)(atomic_load(&tail_delay_nanoseconds) %
		       NANOSECONDS_PER_SECOND)
	};
	if (is_scripted && script_cursor >= atomic_load(&tail_delay_draws) &&
	    nanosleep(&tail_pause, NULL) != 0) {
		return false;
	}
	if (is_front) {
		atomic_fetch_add(&front_rows_seen, block.row_count);
		return true;
	}
	atomic_fetch_add(&rows_seen, block.row_count);
	for (uint32_t row = 0; trace_slots != NULL && row <= block.row_count;
	     row++) { /* the step's drawing rows' slots, then the step's end */
		struct step_row_record traced = { .session_slot =
							  STEP_NO_SESSION,
						  .flags = STEP_ROW_LOGITS };
		if (row < block.row_count)
			memcpy(&traced,
			       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
				       (size_t)row * STEP_ROW_BYTES_VALUE,
			       sizeof(traced));
		const uint32_t place = atomic_load(&trace_count);
		if ((traced.flags & STEP_ROW_LOGITS) != 0 &&
		    place < trace_capacity) {
			trace_slots[place] = traced.session_slot;
			atomic_store(&trace_count, place + 1u);
		}
	}
	if (block.row_count > TEST_SERVING_MOST_ROWS) {
		for (uint32_t i = 0; i < SLABS; i++) {
			struct step_result part = answer;
			part.row_count = i == 0 ?
						 TEST_SERVING_MOST_ROWS :
						 block.row_count -
							 TEST_SERVING_MOST_ROWS;
			const unsigned char *view =
				arena + TARGET_VIEW_OFFSET +
				(size_t)i * TARGET_VIEW_BYTES;
			struct step_block header;
			memcpy(&header, view, sizeof(header));
			if (header.sequence != part.sequence ||
			    header.row_count != part.row_count ||
			    memcmp(view + sizeof(header),
				   arena + STEP_OFFSET +
					   STEP_BLOCK_BYTES_VALUE +
					   (size_t)i * TEST_SERVING_MOST_ROWS *
						   STEP_ROW_BYTES_VALUE,
				   (size_t)part.row_count *
					   STEP_ROW_BYTES_VALUE) != 0)
				return false;
			if (i != 0 && bad_slab)
				part.sequence++;
			memcpy(arena + RESULT_OFFSET +
				       (size_t)i *
					       PROGRAM_BATCH_SLAB_RESULT_BYTES,
			       &part, sizeof(part));
		}
	} else
		memcpy(arena + RESULT_OFFSET, &answer, sizeof(answer));
	bool keeps_logits = !row_logits_on_flag;
	for (uint32_t row = 0; row < block.row_count; row++) {
		struct step_row_record step_row;
		memcpy(&step_row,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)row * STEP_ROW_BYTES_VALUE,
		       sizeof(step_row));
		keeps_logits = keeps_logits ||
			       (step_row.flags & STEP_ROW_WHOLE) != 0;
	}
	for (uint32_t row = 0; row < block.row_count; row++) {
		struct step_row_record step_row;
		struct step_session own;
		memcpy(&step_row,
		       arena + STEP_OFFSET + STEP_BLOCK_BYTES_VALUE +
			       (size_t)row * STEP_ROW_BYTES_VALUE,
		       sizeof(step_row));
		memcpy(&own,
		       arena + SESSION_OFFSET +
			       (size_t)step_row.session_slot *
				       STEP_SESSION_BYTES,
		       sizeof(own));
		const bool draws = (step_row.flags & STEP_ROW_LOGITS) != 0;
		if ((uint32_t)step_row.position ==
		    atomic_load(&fault_position)) {
			if (!atomic_load(&fault_hangs))
				return false; /* the model faults: the card fails */
			const bool on_lane = card_index >=
					     TEST_HOST_MEMORY_BACKEND_LANE(0u);
			atomic_store(&queue_hangs[on_lane ? 1u : 0u], true);
		}
		precedes_fault = precedes_fault ||
				 (uint32_t)step_row.position + 1u ==
					 atomic_load(&fault_position);
		is_held_behind = is_held_behind ||
				 (uint32_t)step_row.position ==
					 atomic_load(&held_position);
		if (step_row.session_slot == 0 &&
		    (uint32_t)step_row.position == atomic_load(&round_place) &&
		    (card_index >= TEST_HOST_MEMORY_BACKEND_LANE(0u)) !=
			    atomic_load(&round_on_lane))
			atomic_store(&round_followed, true);
		unsigned char *const state =
			memory + STATE_OFFSET +
			(size_t)step_row.session_slot *
				TEST_SERVING_STATE_POSITIONS;
		state[(uint32_t)step_row.position % ring_positions] =
			(unsigned char)step_row.token_id;
		if (step_row.session_slot == 0)
			atomic_store(&tokens_read[(uint32_t)step_row.position %
						  ring_positions],
				     (uint32_t)step_row.token_id);
		uint32_t token = TEST_SERVING_END_TOKEN;
		for (uint32_t index = 0;
		     !is_function_model && index <= script_cursor &&
		     script[index] != TEST_SERVING_END_TOKEN;
		     index++) {
			token = index == script_cursor ?
					script[index] :
					token; /* the script ends at its end token */
		}
		token = is_function_model && draws ?
				function_drawn(state, &own,
					       (uint32_t)step_row.position) :
				token;
		if (is_function_model && pool_granule_bytes != 0 &&
		    !pool_units_hold(memory, state, step_row.session_slot,
				     (uint32_t)step_row.position))
			return false; /* a page of the session was lost */
		if (is_sampling_model && draws)
			token = step_row.token_id == 'K' ||
						step_row.token_id == 'U' ?
					TEST_SERVING_END_TOKEN :
				own.top_k != 0 ? 'K' :
						 'U';
		if (is_reasoning_model && draws) {
			const uint32_t slot = step_row.session_slot;
			if (step_row.token_id ==
			    TEST_SERVING_REASONING_BEGIN_TOKEN)
				reasoning_offsets[slot] = 0;
			token = step_row.token_id ==
						TEST_SERVING_REASONING_END_TOKEN ?
					'A' :
				step_row.token_id == 'A' ?
					TEST_SERVING_END_TOKEN :
				reasoning_offsets[slot] <
						reasoning_script_count ?
					reasoning_script[reasoning_offsets[slot]] :
					'r';
			reasoning_offsets[slot]++;
		}
		struct step_row_result result = {
			.token_id = draws ? (int32_t)token : STEP_NO_TOKEN,
			.logit = draws ? (float)step_row.position : 0.0f
		};
		if (draws && (uint32_t)step_row.position ==
				     atomic_load(&numberless_position))
			result = (struct step_row_result){ 0, NAN };
		const bool is_numberless_rest = (uint32_t)step_row.position ==
						atomic_load(&numberless_rest);
		/* the head: the draw's logit the row's position, every other below; not kept: in another order */
		for (uint32_t column = 0;
		     draws && column < TEST_SERVING_VOCABULARY; column++) {
			const float logit =
				column == token	   ? result.logit :
				is_numberless_rest ? NAN :
				keeps_logits ? -(float)(column + 1u) :
					       (float)column -
						       TEST_SERVING_VOCABULARY;
			memcpy(arena + LOGITS_OFFSET +
				       ((size_t)(row % TEST_SERVING_MOST_ROWS) *
						TEST_SERVING_VOCABULARY +
					column) *
					       sizeof(logit),
			       &logit, sizeof(logit));
		}
		script_cursor += draws && is_scripted ? 1u : 0u;
		memcpy(arena + RESULT_OFFSET + STEP_RESULT_BYTES +
			       (row >= TEST_SERVING_MOST_ROWS ?
					STEP_RESULT_BYTES :
					0u) +
			       (size_t)row * STEP_ROW_RESULT_BYTES,
		       &result, sizeof(result));
	}
	atomic_fetch_add(&steps, 1u);
	if (is_held_behind)
		atomic_store(&held_position, UINT32_MAX);
	if (is_held_behind ||
	    (precedes_fault && atomic_load(&holds_failing_step)))
		atomic_store(&steps_held, true);
	return true;
}

/* Whether a wait is over within the limit: at once, unless what it waits for hangs. */
static bool is_answered(const atomic_bool *hangs, uint64_t limit)
{
	const struct timespec look = { .tv_nsec = LOOK_NANOSECONDS };
	for (uint64_t waited = 0; atomic_load(hangs) && waited < limit;
	     waited += LOOK_NANOSECONDS)
		(void)nanosleep(&look, NULL);
	return !atomic_load(hangs);
}

static const atomic_bool *hangs_of(const struct device_card *queue)
{
	return &queue_hangs[queue == lane_cards[0] ? 1u : 0u];
}

/* test_serving_set_pool's backend: its waits for a queue */
MUST_CHECK static result_status pool_launch_wait(struct device_card *queue,
						 uint64_t limit)
{
	return is_answered(hangs_of(queue), limit) ?
		       test_host_memory_backend.launch_wait(queue, limit) :
		       STATUS_TIMED_OUT;
}

MUST_CHECK static result_status
pool_upload_wait(struct device_card *queue, uint64_t ticket, uint64_t limit)
{
	return is_answered(hangs_of(queue), limit) ?
		       test_host_memory_backend.upload_wait(queue, ticket,
							    limit) :
		       STATUS_TIMED_OUT;
}

MUST_CHECK static result_status
pool_mark_passed(struct device_card *queue, uint32_t mark, bool *passed_out)
{
	const result_status status =
		test_host_memory_backend.mark_passed(queue, mark, passed_out);
	*passed_out = *passed_out && !atomic_load(hangs_of(queue));
	return status;
}

/* Whether some slot's unit for a row at position is in these granules of the pool. */
static bool pool_covers(uint64_t first, uint64_t count, uint32_t position)
{
	bool covers = false;
	for (uint32_t slot = 0; slot < slot_count && !covers; slot++) {
		const uint64_t granule =
			(POOL_OFFSET + slot * pool_stride +
			 (uint64_t)position * POOL_UNIT_BYTES) /
			pool_granule_bytes;
		covers = granule >= first && granule < first + count;
	}
	return covers;
}

/* test_serving_set_pool's backend: card 0's holds counted a granule over the host memory, which backs every byte; past
 * the budget the card is full */
MUST_CHECK static result_status pool_hold(struct device_card *card,
					  uint64_t first, uint64_t count)
{
	(void)card;
	/* the stepping thread asks, the engine's lock not held */
	if (engine != NULL && engine_failure(engine) != STATUS_OK)
		atomic_fetch_add(&holds_behind_failure, 1u);
	if (first + count > POOL_GRANULES_MOST)
		return STATUS_INVALID_ARGUMENT;
	if ((pool_holds_now + count + atomic_load(&pool_foreign)) *
		    pool_granule_bytes >
	    pool_budget_bytes)
		return STATUS_OUT_OF_MEMORY;
	/* the engine's thread, about to queue the step */
	if (atomic_load(&holds_failing_step) &&
	    pool_covers(first, count, atomic_load(&fault_position)))
		atomic_store(&failing_step_queued, true);
	for (uint64_t granule = first; granule < first + count; granule++)
		pool_hold_counts[granule]++;
	arena_runs_held(&pool_runs, first, count);
	pool_holds_now += count;
	pool_holds_taken += count;
	pool_holds_peak = pool_holds_now > pool_holds_peak ? pool_holds_now :
							     pool_holds_peak;
	return STATUS_OK;
}

/* It waits for everything queued on the card: with the step that hangs among it, its whole limit. */
MUST_CHECK static result_status pool_drop(struct device_card *card,
					  uint64_t first, uint64_t count,
					  uint64_t limit)
{
	(void)card;
	if (first + count > POOL_GRANULES_MOST)
		return STATUS_INVALID_ARGUMENT;
	for (uint64_t granule = first; granule < first + count; granule++)
		if (pool_hold_counts[granule] == 0)
			return STATUS_INVALID_ARGUMENT;
	if (atomic_load(&fault_hangs) && atomic_load(&failing_step_queued)) {
		atomic_fetch_add(&drops_beside_hang, 1u);
		return is_answered(&fault_hangs, limit) ? STATUS_OK :
							  STATUS_TIMED_OUT;
	}
	unsigned char *const arena = atomic_load(&pool_arena);
	for (uint64_t granule = first; granule < first + count; granule++) {
		pool_hold_counts[granule]--;
		if (pool_hold_counts[granule] == 0 && is_function_model &&
		    arena != NULL)
			memset(arena + granule * pool_granule_bytes, UINT8_MAX,
			       pool_granule_bytes);
	}
	arena_runs_dropped(&pool_runs, pool_hold_counts, first, count);
	pool_holds_now -= count;
	return STATUS_OK;
}

void test_serving_set_pool(uint64_t granule_bytes, uint64_t budget_bytes,
			   uint32_t ahead_tokens)
{
	pool_granule_bytes = granule_bytes;
	pool_budget_bytes = budget_bytes;
	pool_ahead_tokens = ahead_tokens;
}

void test_serving_set_pool_host_copy(uint32_t flush_tokens)
{
	pool_flush_tokens = flush_tokens;
}

void test_serving_set_pool_foreign(uint64_t granules)
{
	atomic_store(&pool_foreign, granules);
}

void test_serving_set_pool_growth(uint32_t tokens)
{
	pool_growth = tokens;
}

void test_serving_set_file_limit(uint32_t limit_ms)
{
	file_limit_ms = limit_ms;
}

uint64_t test_serving_pool_peak(void)
{
	return pool_holds_peak;
}

uint64_t test_serving_pool_taken(void)
{
	return pool_holds_taken;
}

uint32_t test_serving_holds_behind_failure(void)
{
	return atomic_load(&holds_behind_failure);
}

uint32_t test_serving_pool_unheld(void)
{
	return arena_runs_unheld(&pool_runs, pool_hold_counts);
}

uint64_t test_serving_pool_holds(uint32_t slot)
{
	uint64_t holds = 0;
	if (pool_granule_bytes == 0)
		return 0;
	const uint64_t first = (POOL_OFFSET + (uint64_t)slot * pool_stride) /
			       pool_granule_bytes,
		       end = (POOL_OFFSET +
			      ((uint64_t)slot + 1u) * pool_stride +
			      pool_granule_bytes - 1u) /
			     pool_granule_bytes;
	for (uint64_t granule = first;
	     granule < end && granule < POOL_GRANULES_MOST; granule++)
		holds += pool_hold_counts[granule];
	return holds;
}

/* test_serving_set_lane's: each card's second queue, the same programs over the lane's areas, joined to the driver. */
MUST_CHECK static result_status lane_opened(uint32_t card_count,
					    uint32_t program_total)
{
	struct step_driver *lane = NULL;
	result_status status = STATUS_OK;
	uint32_t kernel = 0;
	for (uint32_t card = 0; card < card_count && status == STATUS_OK;
	     card++) {
		status = test_host_memory_backend.queue_open(
			cards[card], BACKEND_QUEUE_LANE, &lane_cards[card]);
		status = status != STATUS_OK ?
				 status :
				 test_host_memory_backend.kernel_prepare(
					 lane_cards[card], KERNEL_FILE_FILL,
					 KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
					 &kernel);
	}
	for (uint32_t index = 0; index < HAND_OFFS; index++) {
		lane_hand_offs[index] = hand_offs[index];
		lane_hand_offs[index].source_offset += LANE_AREAS;
		lane_hand_offs[index].destination_offset += LANE_AREAS;
	}
	for (uint32_t program = 0; program < program_total; program++) {
		for (uint32_t card = 0; card < card_count; card++) {
			struct program_card_record *const record =
				&lane_program_cards[program][card];
			*record = program_cards[program][card];
			if (record->view_count != 0)
				record->views = lane_views;
			uint64_t *const areas[] = { &record->step_offset,
						    &record->session_offset,
						    &record->result_offset,
						    &record->round_offset,
						    &record->logits_offset };
			for (uint32_t area = 0;
			     area < sizeof(areas) / sizeof(areas[0]); area++)
				*areas[area] +=
					*areas[area] == PROGRAM_NOWHERE ?
						0u :
						LANE_AREAS;
		}
		lane_programs[program] = programs[program];
		lane_programs[program].cards = lane_program_cards[program];
		lane_programs[program].hand_offs =
			programs[program].hand_offs != NULL ? lane_hand_offs :
							      NULL;
		lane_pointers[program] = &lane_programs[program];
	}
	status = status != STATUS_OK ?
			 status :
			 step_driver_create(&model_backend, lane_cards,
					    lane_pointers, program_total, NULL,
					    &test_step_model_numbers,
					    WAIT_LIMIT, &lane);
	status = status != STATUS_OK ?
			 status :
			 step_pipeline_start(lane, pipeline_depth);
	status = status != STATUS_OK ?
			 status :
			 step_lane_attach(driver, lane, lane_beside);
	if (status != STATUS_OK)
		step_driver_destroy(lane);
	return status;
}

/* test_serving_set_images's encoder: of any image, a launch a turn, the records zeros */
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
		.context_token_limit = programs[0].limits.context_token_limit,
		.session_capacity = slot_count,
		.embedding_rows = IMAGE_ROWS_MOST,
		.resident_most = 1u
	};
}

MUST_CHECK static result_status
encoder_create(const struct backend_operations *backend,
	       struct device_card *card, uint32_t arithmetic_class,
	       struct model_encoder **encoder_out)
{
	const struct fill_record turn = { .value = ENCODE_VALUE };
	uint32_t kernel = 0;
	(void)arithmetic_class;
	*encoder_out = NULL;
	const result_status status = backend->kernel_prepare(
		card, KERNEL_FILE_FILL, KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
		&kernel);
	image_launch_count = image_turns;
	for (uint32_t launch = 0; launch < image_launch_count; launch++)
		prepare_launch_fill(&image_launches[launch], kernel, 1, 1, 1, 0,
				    &turn, sizeof(turn));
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
	return image_launches;
}

static bool encoder_image_admitted(const struct image_plan *image)
{
	return image->token_count <= IMAGE_ROWS_MOST;
}

MUST_CHECK static result_status
encoder_image_prepare(struct model_encoder *encoder,
		      const struct model_plan *plan,
		      const struct image_plan *image, uint32_t slot,
		      uint32_t embedding_row, uint32_t *launch_count_out)
{
	(void)encoder;
	(void)plan;
	(void)slot;
	*launch_count_out = image_launch_count;
	return embedding_row + image->token_count <= IMAGE_ROWS_MOST ?
		       STATUS_OK :
		       STATUS_INVALID_ARGUMENT;
}

static void encoder_session_write(const struct model_image_session *session,
				  unsigned char *bytes)
{
	(void)session;
	(void)bytes;
}

/* The encoder attached, the programs their own image variants. */
MUST_CHECK static result_status images_opened(void)
{
	static const struct model_encoder_operations encoder = {
		.describe = encoder_describe,
		.create = encoder_create,
		.destroy = encoder_destroy,
		.launches = encoder_launches,
		.image_admitted = encoder_image_admitted,
		.image_prepare = encoder_image_prepare,
		.session_write = encoder_session_write
	};
	/* a plan that only the encoder would read */
	const struct model_plan *const plan =
		(const struct model_plan *)&programs[0];
	const result_status status = step_images_attach(driver, &encoder, plan,
							ARITHMETIC_CLASS_SM_80);
	return status != STATUS_OK ?
		       status :
		       step_image_programs_attach(driver, pointers,
						  engine_rows == 1 ? 1u :
								     PROGRAMS);
}

/* engine_row_logits over the stand-in model's head */
MUST_CHECK static result_status row_logits_read(void *context, bool on_lane,
						uint32_t row, float *logits_out)
{
	const uint64_t row_bytes = TEST_SERVING_VOCABULARY * sizeof(float);
	(void)context;
	return step_arena_read(on_lane ? step_lane_of(driver) : driver, 0,
			       (on_lane ? LANE_AREAS : 0u) + LOGITS_OFFSET +
				       row * row_bytes,
			       row_bytes, logits_out);
}

void test_serving_set_row_logits(bool given)
{
	row_logits_given = given;
}

void test_serving_set_row_logits_on_flag(bool flagged)
{
	row_logits_on_flag = flagged;
}

result_status test_serving_open(uint32_t context_tokens,
				const uint32_t *const *scripts,
				uint32_t script_count,
				struct inference_engine **engine_out)
{
	const struct program_limits limits = {
		.context_token_limit = context_tokens,
		.row_capacity = two_slabs ? TARGET_ROWS : engine_rows,
		.session_capacity = slot_count,
		.state_width = STATE_WIDTH_16,
		.draft_positions = device_draft ? device_block : 0
	};
	const struct engine_description_record description = {
		.model_name = TEST_SERVING_MODEL,
		.session_slot_count = slot_count,
		.context_token_limit = context_tokens,
		.vocabulary_size = TEST_SERVING_VOCABULARY,
		.end_token_id = TEST_SERVING_END_TOKEN,
		.front_steps = cone_rows != 0 ? 1u : 0u,
		.chunks_in_flight = cone_margin != 0 ? 1u : 0u,
		.prefill_margin = cone_margin,
		.speculative_depth = draft_positions,
		.prefill_first = configured_prefill_first,
		.prefill_order = configured_prefill_order,
		.prefill_order_wait = configured_prefill_order_wait,
		.lookup_ngram_most = NGRAM_MOST,
		.lookup_ngram_least = NGRAM_LEAST,
		.draft_policy = configured_policy,
		.hybrid_lookup_min = configured_lookup_min,
		.draft_learned_acceptance = configured_learned_acceptance,
		.draft_session_acceptance = configured_session_acceptance,
		.draft_start_economic = configured_start_economic,
		.draft_lone_fixed = configured_lone_fixed,
		.draft_lone_rounds = configured_lone_rounds,
		.draft_round_steps = configured_round_steps,
		.draft_sampled_block = configured_sampled_block,
		.ignore_eos = configured_ignore_eos,
		.pair_prices = { .slabs_us = { [SHARED_SLABS_LEAST_USERS] =
						       two_slabs ? 1.0 : 0.0,
					       two_slabs ? 1.0 : 0.0 } },
		.pair_users_from = configured_pair_users,
		.lane_pair_users_from = configured_lane_pair_users,
		.lane_pair_steps = configured_lane_pair_steps,
		.lane_more_steps_from = configured_lane_more_steps_from,
		.weights_digest = configured_weights,
		.snapshot_identity = configured_arithmetic,
		.image_math_identity = configured_encoder,
		.pool_growth_tokens = pool_growth,
		.session_file_limit_ms = file_limit_ms,
		.row_logits = row_logits_given ? row_logits_read : NULL,
		.row_logits_on_flag = row_logits_on_flag
	};
	const struct fill_record records[TARGET_LAUNCHES] = {
		{ .value = FRONT_VALUE }, { 0 }
	};
	const struct fill_record draft_record = { .value = DRAFT_VALUE },
				 pair_record = { .value = DRAFT_PAIR_VALUE };
	const uint32_t program_total =
		engine_rows == 1 ? 1u :
		(configured_pair_users | configured_lane_pair_users) != 0 &&
				configured_pairs != TEST_SERVING_PAIRS_MISSING ?
				   PROGRAMS + pair_width - 1u +
					   (two_slabs ? SLAB_PROGRAMS : 0u) :
				   PROGRAMS;
	const struct fill_record echo_records[CARDS][LAUNCHES] = {
		{ { .value = ECHO_VALUE }, { 0 } }, { { .value = PASS_VALUE } }
	};
	/* one card: a front's launch (with a cone) and the model's; interleaved: card 0, card 1, card 0 again */
	const bool is_interleaved = interleaved;
	const uint32_t card_count = is_interleaved ? CARDS : 1u,
		       launch_count = cone_rows != 0 ? TARGET_LAUNCHES : 1u;
	static const uint32_t segment_cards[SEGMENTS] = { 0, 1, 0, 0 },
			      segment_launches[SEGMENTS] = { 0, 0, 1,
							     TARGET_LAUNCHES };
	/* an image's rows read a token of the vocabulary here */
	struct step_model_numbers numbers = test_step_model_numbers;
	numbers.image_token_id = image_turns != 0 ? TEST_SERVING_IMAGE_TOKEN :
						    numbers.image_token_id;
	uint32_t kernel = 0;
	model_scripts = scripts;
	model_script_count = script_count;
	script_cursor = 0;
	last_position = -1;
	atomic_store(&step_delay_nanoseconds, 0);
	atomic_store(&tail_delay_draws, UINT32_MAX);
	atomic_store(&tail_delay_nanoseconds, 0);
	atomic_store(&rows_seen, 0);
	atomic_store(&front_rows_seen, 0);
	atomic_store(&fault_position, UINT32_MAX);
	atomic_store(&held_position, UINT32_MAX);
	atomic_store(&numberless_position, UINT32_MAX);
	atomic_store(&numberless_rest, UINT32_MAX);
	atomic_store(&holds_failing_step, false);
	atomic_store(&failing_step_queued, false);
	test_serving_hold_round(false, UINT32_MAX);
	atomic_store(&fault_hangs, false);
	for (uint32_t queue = 0; queue < QUEUES; queue++)
		atomic_store(&queue_hangs[queue], false);
	atomic_store(&drops_beside_hang, 0);
	atomic_store(&holds_behind_failure, 0);
	atomic_store(&image_began, false);
	atomic_store(&device_rounds, 0);
	atomic_store(&device_short_rounds, 0);
	atomic_store(&asking_slots, 0);
	atomic_store(&whole_slots, 0);
	atomic_store(&lane_pair_steps, 0);
	atomic_store(&device_rejections, 0);
	session_ranges[0] =
		(struct session_range){ STATE_OFFSET,
					TEST_SERVING_STATE_POSITIONS,
					context_tokens,
					1,
					1,
					0,
					0 };
	uint32_t range_count =
		1u; /* what follows in the order of the identities */
	checkpoint_range =
		(struct window_checkpoint){ STATE_OFFSET,
					    CHECKPOINT_OFFSET,
					    TEST_SERVING_STATE_POSITIONS,
					    ring_positions,
					    1,
					    model_window - 1u,
					    0 };
	const uint64_t pool_slot_bytes =
		(uint64_t)context_tokens * POOL_UNIT_BYTES;
	pool_stride = pool_slot_bytes > PROGRAM_POOL_LEAST_GROWING_BYTES ?
			      pool_slot_bytes :
			      PROGRAM_POOL_LEAST_GROWING_BYTES;
	if (pool_granule_bytes != 0 &&
	    (is_interleaved || context_tokens > TEST_SERVING_STATE_POSITIONS ||
	     (POOL_OFFSET + (uint64_t)slot_count * pool_stride) /
			     pool_granule_bytes >
		     POOL_GRANULES_MOST))
		return STATUS_INVALID_ARGUMENT;
	if ((configured_pair_users | configured_lane_pair_users) != 0 &&
	    slot_count > PAIR_MOST_SLOTS)
		return STATUS_INVALID_ARGUMENT;
	if (lane_beside != 0 && (!is_function_model || pipeline_depth == 1))
		return STATUS_INVALID_ARGUMENT;
	arena_bytes = pool_granule_bytes != 0 ?
			      POOL_OFFSET + (uint64_t)slot_count * pool_stride :
		      lane_beside != 0 ? LANE_AREAS + STATE_OFFSET :
					 ARENA_BYTES;
	model_backend = test_host_memory_backend;
	model_backend.launch_run = model_launch_run;
	if (pool_granule_bytes != 0) {
		session_ranges[range_count++] =
			(struct session_range){ .offset = POOL_OFFSET,
						.session_stride = pool_stride,
						.unit_count = context_tokens,
						.unit_bytes = POOL_UNIT_BYTES,
						.unit_tokens = 1,
						.card = 0,
						.identity =
							POOL_RANGE_IDENTITY };
		memset(pool_hold_counts, 0, sizeof(pool_hold_counts));
		pool_runs = (struct arena_runs){ 0 };
		pool_holds_now = 0;
		pool_holds_peak = 0;
		atomic_store(&pool_foreign, 0);
		pool_holds_taken = 0;
		atomic_store(&pool_arena, NULL);
		model_backend.arena_hold = pool_hold;
		model_backend.arena_drop = pool_drop;
		model_backend.launch_wait = pool_launch_wait;
		model_backend.upload_wait = pool_upload_wait;
		model_backend.mark_passed = pool_mark_passed;
	}
	if (device_draft)
		session_ranges[range_count++] =
			(struct session_range){ DRAFT_STATE_OFFSET,
						TEST_SERVING_STATE_POSITIONS,
						context_tokens,
						1,
						1,
						0,
						DRAFT_RANGE_IDENTITY };
	test_host_memory_backend_reset(card_count, arena_bytes);
	result_status status = STATUS_OK;
	for (uint32_t card = 0; card < card_count; card++) {
		test_host_memory_backend_set_arithmetic_class(
			card, ARITHMETIC_CLASS_SM_80);
		status = status != STATUS_OK ?
				 status :
				 test_host_memory_backend.card_open(
					 card, arena_bytes, &cards[card]);
		status = status != STATUS_OK ?
				 status :
				 test_host_memory_backend.kernel_prepare(
					 cards[card], KERNEL_FILE_FILL,
					 KERNEL_FILL_WORDS, FILL_RECORD_BYTES,
					 &kernel);
	}
	status = status != STATUS_OK ?
			 status :
			 test_host_memory_backend_set_stand_in(
				 KERNEL_FILE_FILL, KERNEL_FILL_WORDS,
				 model_stand_in, NULL);
	for (uint32_t program = 0; program < MOST_PROGRAMS; program++) {
		const bool larger = two_slabs &&
				    program >= MOST_PROGRAMS - SLAB_PROGRAMS;
		const uint32_t row_count = larger	? TARGET_ROWS :
					   program == 0 ? 1u :
							  engine_rows;
		const bool is_pair = program >= PROGRAMS;
		for (uint32_t card = 0; card < card_count; card++) {
			const uint32_t target_launches =
				is_interleaved ? TARGET_LAUNCHES - card :
						 launch_count;
			const uint32_t card_launches =
				target_launches +
				(card == 0 && device_draft ? 1u : 0u);
			for (uint32_t launch = 0; launch < card_launches;
			     launch++) { /* the model's last */
				const struct fill_record *const record =
					launch >= target_launches ?
						(is_pair ? &pair_record :
							   &draft_record) :
					is_interleaved ?
						&echo_records[card][launch] :
						&records[TARGET_LAUNCHES -
							 launch_count + launch];
				prepare_launch_fill(
					&launches[program][card][launch],
					kernel, row_count, 1, 1, 0, record,
					sizeof(*record));
			}
			program_cards[program][card] =
				(struct program_card_record){
					.launches = launches[program][card],
					.arena_byte_count = arena_bytes,
					.step_offset = STEP_OFFSET,
					.session_offset =
						card == 0 ? SESSION_OFFSET :
							    PROGRAM_NOWHERE,
					.result_offset =
						card == 0 ? RESULT_OFFSET :
							    PROGRAM_NOWHERE,
					.round_offset =
						card == 0 && device_draft ?
							ROUND_OFFSET :
							PROGRAM_NOWHERE,
					.logits_offset =
						card == 0 ? LOGITS_OFFSET :
							    PROGRAM_NOWHERE,
					.streams_offset = PROGRAM_NOWHERE,
					.carried_pre_offset = PROGRAM_NOWHERE,
					.engram_rows_offset = PROGRAM_NOWHERE,
					.views = larger ? target_views : NULL,
					.view_count = larger ? SLABS : 0u,
					.launch_count = card_launches
				};
		}
		const uint32_t target_segments =
			is_interleaved ? TARGET_SEGMENTS : launch_count;
		const uint32_t segment_count =
			target_segments + (device_draft ? 1u : 0u);
		for (uint32_t segment = 0; segment < segment_count; segment++) {
			segments[program][segment] = (struct segment_record){
				.card = is_interleaved ?
						segment_cards[segment] :
						0,
				.stage = segment,
				.layer = SEGMENT_NO_LAYER,
				.first_launch =
					is_interleaved ?
						segment_launches[segment] :
						segment,
				.launch_count = 1
			};
		}
		programs[program] = (struct execution_program){
			.cards = program_cards[program],
			.segments = segments[program],
			.hand_offs = is_interleaved ? hand_offs : NULL,
			.limits = limits,
			.card_count = card_count,
			.segment_count = segment_count,
			.hand_off_count = is_interleaved ? HAND_OFFS : 0,
			.row_count = row_count,
			.session_ranges = session_ranges,
			.session_range_count =
				context_tokens > TEST_SERVING_STATE_POSITIONS ?
					0u :
					range_count,
			.front_segment_count =
				is_interleaved ? 0 : launch_count - 1u,
			.cone_rows = cone_rows,
			.draft_segment_first = target_segments,
			.draft_sessions =
				is_pair ?
					PAIR_ROUNDS + program - PROGRAMS -
						(larger ? SLAB_PROGRAMS : 0u) :
					0u,
			.checkpoints = &checkpoint_range,
			.checkpoint_count =
				ring_positions == TEST_MODEL_RING_SLOTS &&
						model_window ==
							TEST_MODEL_WINDOW ?
					1u :
					0u
		};
		pointers[program] = &programs[program];
	}
	status = status != STATUS_OK ?
			 status :
			 step_driver_create(&model_backend, cards, pointers,
					    program_total, NULL, &numbers,
					    WAIT_LIMIT, &driver);
	const uint64_t
		pool_granules[BACKEND_MAXIMUM_CARDS] = { pool_granule_bytes },
		pool_budgets[BACKEND_MAXIMUM_CARDS] = { pool_budget_bytes };
	status = status != STATUS_OK || image_turns == 0 ? status :
							   images_opened();
	status = status != STATUS_OK || pipeline_depth == 1 ?
			 status :
			 step_pipeline_start(driver, pipeline_depth);
	status = status != STATUS_OK || lane_beside == 0 ?
			 status :
			 lane_opened(card_count, program_total);
	/* behind the lane, as a serve attaches them */
	status = status != STATUS_OK || pool_granule_bytes == 0 ?
			 status :
			 step_pool_attach(driver, pool_granules, pool_budgets,
					  pool_ahead_tokens);
	status = status != STATUS_OK || pool_granule_bytes == 0 ||
				 pool_flush_tokens == 0 ?
			 status :
			 step_pool_host_attach(driver, pool_flush_tokens);
	status = status != STATUS_OK ? status :
				       engine_create(driver, &description,
						     &test_engine_model_numbers,
						     engine_rows, &engine);
	if (status != STATUS_OK) {
		test_serving_close();
		return status;
	}
	if (metrics_enabled) {
		status = engine_stats_metrics_enable(engine, true);
		if (status != STATUS_OK) {
			test_serving_close();
			return status;
		}
	}
	*engine_out = engine;
	return STATUS_OK;
}

void test_serving_set_metrics(bool enabled)
{
	metrics_enabled = enabled;
}

bool test_serving_metrics_valid(void)
{
	if (!metrics_enabled || engine == NULL)
		return true;
	/* A final event can precede the worker's publication lock by a scheduler turn. */
	for (uint32_t attempt = 0; attempt < METRICS_PUBLICATION_TRIES;
	     attempt++) {
		static struct test_stats_tables snapshot_tables;
		struct engine_stats snapshot = { TEST_STATS_TABLES(
			snapshot_tables) };
		if (engine_stats_counters(engine, &snapshot) != STATUS_OK)
			return false;
		if (snapshot.slots_busy != 0)
			return true; /* intentional destruction/cancellation of an in-flight command */
		uint64_t samples = 0;
		for (uint32_t bucket = 0; bucket <= STATS_ITERATION_BUCKETS;
		     bucket++)
			samples += snapshot.iteration_tokens[bucket];
		if (samples == snapshot.steps_landed &&
		    snapshot.iteration_token_sum ==
			    snapshot.prefill_tokens + snapshot.generated_tokens)
			return true;
		const struct timespec pause = {
			.tv_nsec = METRICS_PUBLICATION_PAUSE_NS
		};
		(void)nanosleep(&pause, NULL);
	}
	return false;
}

void test_serving_close(void)
{
	test_serving_steps_released();
	engine_destroy(engine);
	step_driver_destroy(driver);
	for (uint32_t card = 0; card < CARDS; card++) {
		test_host_memory_backend.card_close(lane_cards[card],
						    WAIT_LIMIT);
		test_host_memory_backend.card_close(cards[card], WAIT_LIMIT);
		lane_cards[card] = NULL;
		cards[card] = NULL;
	}
	engine = NULL;
	driver = NULL;
	atomic_store(&steps, 0);
}

void test_serving_set_interleaved(uint32_t depth)
{
	interleaved = depth != 0;
	pipeline_depth = depth != 0 ? depth : 1u;
}

void test_serving_set_lane(uint32_t most_beside)
{
	lane_beside = most_beside;
}

void test_serving_set_numberless_position(uint32_t position)
{
	atomic_store(&numberless_position, position);
}

void test_serving_set_numberless_rest(uint32_t position)
{
	atomic_store(&numberless_rest, position);
}

void test_serving_set_fault_position(uint32_t position)
{
	atomic_store(&fault_position, position);
}

void test_serving_hold_failing_step(void)
{
	atomic_store(&holds_failing_step, true);
}

void test_serving_hold_behind(uint32_t position)
{
	atomic_store(&held_position, position);
}

void test_serving_hold_round(bool on_lane, uint32_t position)
{
	atomic_store(&round_on_lane, on_lane);
	atomic_store(&round_held, false);
	atomic_store(&round_released, false);
	atomic_store(&round_followed, false);
	atomic_store(&round_faults, false);
	atomic_store(&round_sequence, 0);
	atomic_store(&round_place, UINT32_MAX);
	atomic_store(&round_order, TEST_SERVING_ORDER_OPEN);
	atomic_store(&round_from, position);
}

void test_serving_fault_round(void)
{
	atomic_store(&round_faults, true);
}

bool test_serving_round_awaited(void)
{
	return is_seen(&round_held, EVENT_LIMIT);
}

void test_serving_round_released(void)
{
	atomic_store(&round_released, true);
}

enum test_serving_order test_serving_round_order(void)
{
	const enum test_serving_order order =
		(enum test_serving_order)atomic_load(&round_order);
	return order == TEST_SERVING_ORDER_ALONE &&
			       atomic_load(&round_followed) ?
		       TEST_SERVING_ORDER_KEPT :
		       order;
}

void test_serving_hang_at_fault(void)
{
	atomic_store(&fault_hangs, true);
}

uint32_t test_serving_drops_beside_hang(void)
{
	return atomic_load(&drops_beside_hang);
}

bool test_serving_failing_step_awaited(void)
{
	return is_seen(&failing_step_queued, EVENT_LIMIT);
}

bool test_serving_steps_awaited(void)
{
	return is_seen(&steps_held, EVENT_LIMIT);
}

void test_serving_set_images(uint32_t turns)
{
	image_turns = turns < IMAGE_TURNS_MOST ? turns : IMAGE_TURNS_MOST;
}

bool test_serving_image_awaited(void)
{
	return is_seen(&image_began, EVENT_LIMIT);
}

void test_serving_steps_released(void)
{
	atomic_store(&holds_failing_step, false);
	atomic_store(&steps_held, false);
}

void test_serving_set_cone(uint32_t rows)
{
	cone_rows = rows;
}

void test_serving_set_cone_margin(uint32_t margin)
{
	cone_margin = margin;
}

void test_serving_set_engine(uint32_t slots, uint32_t depth, uint32_t rows,
			     uint32_t positions)
{
	slot_count = slots;
	pipeline_depth = depth;
	engine_rows = rows;
	draft_positions = positions;
}

void test_serving_set_trace(uint32_t *slots, uint32_t capacity)
{
	trace_slots = slots;
	trace_capacity = slots != NULL ? capacity : 0;
	atomic_store(&trace_count, 0);
}

uint32_t test_serving_trace_count(void)
{
	return atomic_load(&trace_count);
}

void test_serving_set_device_block(uint32_t positions)
{
	device_block = positions;
}

void test_serving_set_device_draft(bool enabled, uint32_t rejected_position)
{
	device_draft = enabled;
	device_rejected_position = rejected_position;
	device_low_confidence = STEP_DRAFT_MOST;
	device_wrong_round = false;
}

void test_serving_set_pair_width(uint32_t width)
{
	pair_width = width;
}

void test_serving_set_pairs(uint32_t users_from, enum test_serving_pairs kind)
{
	configured_pair_users = users_from;
	configured_pairs = kind;
}

void test_serving_set_lane_pairs(uint32_t users_from, uint32_t most_steps,
				 uint32_t more_from)
{
	configured_lane_pair_users = users_from;
	configured_lane_pair_steps = most_steps;
	configured_lane_more_steps_from = more_from;
}

void test_serving_set_prefill(uint32_t prefill_first, uint32_t prefill_order,
			      uint32_t prefill_order_wait)
{
	configured_prefill_first = prefill_first;
	configured_prefill_order = prefill_order;
	configured_prefill_order_wait = prefill_order_wait;
}

void test_serving_set_draft_policy(const struct draft_policy_record *policy,
				   uint32_t lookup_min)
{
	configured_policy = policy;
	configured_lookup_min = lookup_min;
}

void test_serving_set_weights(uint64_t digest)
{
	configured_weights = digest;
}

void test_serving_set_arithmetic(uint64_t salt)
{
	configured_arithmetic = salt;
}

void test_serving_set_encoder(uint64_t identity)
{
	configured_encoder = identity;
}

void test_serving_set_ignore_eos(uint32_t ignore_eos)
{
	configured_ignore_eos = ignore_eos;
}

void test_serving_set_learned_acceptance(bool learned)
{
	configured_learned_acceptance = learned ? 1u : 0u;
}

void test_serving_set_session_acceptance(uint32_t level)
{
	configured_session_acceptance = level;
}

void test_serving_set_start_economic(bool economic)
{
	configured_start_economic = economic ? 1u : 0u;
}

void test_serving_set_lone_fixed(bool lone_fixed)
{
	configured_lone_fixed = lone_fixed ? 1u : 0u;
}

void test_serving_set_lone_rounds(bool enabled)
{
	configured_lone_rounds = enabled ? DRAFT_LONE_ROUNDS : 0;
}

void test_serving_set_round_steps(uint32_t most)
{
	configured_round_steps = most;
}

void test_serving_set_sampled_block(uint32_t positions)
{
	configured_sampled_block = positions;
}

void test_serving_set_device_confidence(uint32_t low_position)
{
	device_low_confidence = low_position;
}

void test_serving_set_device_round_fault(bool wrong_emitted)
{
	device_wrong_round = wrong_emitted;
}

uint64_t test_serving_device_rounds(void)
{
	return atomic_load(&device_rounds);
}

uint64_t test_serving_device_short_rounds(void)
{
	return atomic_load(&device_short_rounds);
}

uint32_t test_serving_drafting_slots(bool asked)
{
	return atomic_load(asked ? &asking_slots : &whole_slots);
}

uint64_t test_serving_lane_pair_steps(void)
{
	return atomic_load(&lane_pair_steps);
}

uint32_t test_serving_device_rejections(void)
{
	return atomic_load(&device_rejections);
}

void test_serving_set_function_model(bool is_function, uint32_t period)
{
	is_function_model = is_function;
	copy_period = period;
}

void test_serving_set_function_end(uint32_t position)
{
	function_end_position = position;
}

void test_serving_set_ring(uint32_t positions, uint32_t window)
{
	ring_positions = positions;
	model_window = window;
}

uint64_t test_serving_rows_seen(void)
{
	return atomic_load(&rows_seen);
}

uint64_t test_serving_front_rows_seen(void)
{
	return atomic_load(&front_rows_seen);
}

void test_serving_set_step_delay(uint64_t nanoseconds)
{
	atomic_store(&step_delay_nanoseconds, nanoseconds);
}

void test_serving_set_tail_delay(uint32_t draws, uint64_t nanoseconds)
{
	atomic_store(&tail_delay_nanoseconds, nanoseconds);
	atomic_store(&tail_delay_draws, draws);
}

uint64_t test_serving_step_count(void)
{
	return atomic_load(&steps);
}

void *test_serving_tables(uint64_t *byte_count_out)
{
	static const char *const added[EXTRA_TOKEN_COUNT] = {
		REASONING_END, END_TEXT, REASONING_BEGIN, EXTRA_TOKEN_BYTES
	};
	const uint32_t added_ids[ADDED_TOKENS] = {
		TEST_SERVING_REASONING_END_TOKEN, TEST_SERVING_END_TOKEN,
		TEST_SERVING_REASONING_BEGIN_TOKEN
	};
	const uint32_t added_bytes =
		(uint32_t)(strlen(REASONING_END) + strlen(END_TEXT) +
			   strlen(REASONING_BEGIN) + sizeof(EXTRA_TOKEN_BYTES) -
			   1u);
	struct tokenizer_tables_header header = {
		.format_version = TOKENIZER_TABLES_FORMAT_VERSION,
		.vocabulary_size = TEST_SERVING_VOCABULARY,
		.added_token_count = ADDED_TOKENS,
		.class_block_count = 1,
		.token_byte_count = TOKENIZER_BYTE_VALUES + added_bytes,
		.pretokenizer_kind = TEST_PRETOKENIZER_TABLES_KIND
	};
	memcpy(header.magic, TOKENIZER_TABLES_MAGIC,
	       TOKENIZER_TABLES_MAGIC_BYTES);
	const size_t byte_count =
		sizeof(header) +
		sizeof(uint32_t) * (TEST_SERVING_VOCABULARY + ADDED_TOKENS +
				    TOKENIZER_BYTE_VALUES) +
		sizeof(uint16_t) * TOKENIZER_CLASS_BLOCK_COUNT +
		TOKENIZER_CLASS_BLOCK_CODE_POINTS + header.token_byte_count;
	const size_t rounded = (byte_count / TOKENIZER_TABLES_ALIGNMENT + 1u) *
			       TOKENIZER_TABLES_ALIGNMENT;
	unsigned char *const tables =
		aligned_alloc(TOKENIZER_TABLES_ALIGNMENT, rounded);
	if (tables == NULL) {
		return NULL;
	}
	memset(tables, 0,
	       rounded); /* the class blocks: no class, block 0 for every point */
	unsigned char *cursor = tables;
	memcpy(cursor, &header, sizeof(header));
	cursor += sizeof(header);
	for (uint32_t token = 0, end = 0; token < TEST_SERVING_VOCABULARY;
	     token++, cursor += sizeof(end)) {
		end += token < TOKENIZER_BYTE_VALUES ?
			       1u :
			       (uint32_t)strlen(
				       added[token - TOKENIZER_BYTE_VALUES]);
		memcpy(cursor, &end, sizeof(end));
	}
	memcpy(cursor, added_ids, sizeof(added_ids));
	cursor += sizeof(added_ids);
	for (uint32_t byte = 0; byte < TOKENIZER_BYTE_VALUES;
	     byte++, cursor += sizeof(byte)) {
		memcpy(cursor, &byte, sizeof(byte));
	}
	cursor += sizeof(uint16_t) * TOKENIZER_CLASS_BLOCK_COUNT +
		  TOKENIZER_CLASS_BLOCK_CODE_POINTS;
	for (uint32_t byte = 0; byte < TOKENIZER_BYTE_VALUES; byte++) {
		*cursor++ = (unsigned char)byte;
	}
	for (uint32_t index = 0; index < EXTRA_TOKEN_COUNT; index++) {
		memcpy(cursor, added[index], strlen(added[index]));
		cursor += strlen(added[index]);
	}
	*byte_count_out = byte_count;
	return tables;
}

const unsigned char *test_serving_state(void)
{
	const unsigned char *const arena =
		test_host_memory_backend_arena_of(cards[0]);
	return arena != NULL ? arena + STATE_OFFSET : NULL;
}

uint32_t test_serving_token_read(uint32_t position)
{
	return atomic_load(&tokens_read[position % ring_positions]);
}

void test_serving_set_reasoning_model(bool enabled)
{
	is_reasoning_model = enabled;
}

void test_serving_set_sampling_model(bool enabled)
{
	is_sampling_model = enabled;
}

void test_serving_set_reasoning_script(const uint32_t *tokens, uint32_t count)
{
	reasoning_script = tokens;
	reasoning_script_count = count;
	memset(reasoning_offsets, 0, sizeof(reasoning_offsets));
}
