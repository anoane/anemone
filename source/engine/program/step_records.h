/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * step_records.h: what the host tells the cards about a step, and what the card that samples answers. C11 and CUDA,
 * nothing of the engine included: for the step driver (step.h), the kernels that read a row's position, token or
 * session, and the tests.
 *
 * Contract:
 *   - A card's step area is one struct step_block and, right behind it, row_capacity row records: row r at
 *     the area's offset plus STEP_BLOCK_BYTES_VALUE plus r STEP_ROW_BYTES_VALUE. row_capacity is the plan's and
 *     the program names the area's offset on each card (model_program.h). Before a step's first launch the host writes
 *     the block and rows 0 .. row_count - 1 and uploads them to every card; the rows behind keep a row an earlier
 *     step checked, or the zeros the arena began with. The verification launch writes a draft step area and its
 *     one-row views on the result card in the step it answers, before the draft launches read them. The host's
 *     DRAFTS anchor plus its proposals, one emitted row and the admitted draft block fit inside the context limit.
 *     A padded block sets STEP_BLOCK_PADDED in flags, including its empty views: its router writes
 *     invalid expert picks behind row_count, since prefill expert programs scan their physical capacity.
 *   - Kernels read a row's position, token and session here, at offsets their records name, so no record changes
 *     from step to step. A kernel that writes state (a ring, a pool, key tiles, a compressor's slots) or reads at
 *     indices a kernel or a hand-off wrote (the attention core at a selection's entries, in a row behind perhaps
 *     another group's; the experts at the router's jobs) does so for the rows below row_count only. Another may
 *     compute the rows behind, which nothing reads: it addresses its arrays by row and by a position, token or slot
 *     an earlier step checked, so it stays inside them.
 *   - A row: a position from 0 to the context limit less 1; a token id below the vocabulary; a session slot below
 *     the plan's session capacity; flags of STEP_ROW_* only; the rows of one session its next positions,
 *     ascending and consecutive. A step's rows are all front rows or none, and a front row asks for no logits
 *     (model_program.h: a front step). The step driver holds every row to this before the upload: kernels check
 *     nothing.
 *   - The session settings lie at an offset of the card that samples, slot s at s STEP_SESSION_BYTES,
 *     uploaded when they change and read by the sampler for every row of the slot: seed, temperature and top_p as
 *     front_end_seam.h defines them (a draw keyed by seed, position and token; temperature 0 takes the argmax).
 *   - The result area of the card that samples is one struct step_result and, right behind it, row_capacity
 *     row results. The sampler writes the sequence and row count of the step it answers and, for each row below
 *     row_count, the token drawn and its logit, or STEP_NO_TOKEN and +0 where the row's flags ask for no
 *     logits. The driver takes a result only if its sequence and row count are the step's.
 *   - A record has fixed-width members, widest first, and no padding: its size is asserted in both languages.
 */
#ifndef STEP_RECORDS_H
#define STEP_RECORDS_H

#include <stdint.h>

#include "common/record_layout.h"

#define STEP_WIDE_MOST_ROWS 4096u /* ours: a chunk (wide_prefill.md 2.2) */
#define STEP_HALF_MOST_ROWS \
	(STEP_WIDE_MOST_ROWS / 2u) /* the second tiling's longest view */
#define STEP_WIDE_LEAST_ROWS \
	64u /* ours: a step of fewer rows is thin (wide_prefill.md 3) */
/* scheduler.c's exact plan: a full chunk of at least so many rows lies before a tail of at least as many */
#define STEP_FULL_GRANULE_ROWS 256u

#define STEP_BLOCK_BYTES_VALUE 16u
#define STEP_ROW_BYTES_VALUE 16u
#define STEP_SESSION_BYTES 20u
#define STEP_SESSION_SEED_WORDS 2u
#define STEP_SESSION_SEED_BITS 32u
#define STEP_SESSION_SEED_HIGH 1u
#define STEP_RESULT_BYTES 16u
#define STEP_ROW_RESULT_BYTES 8u
#define STEP_ROW_LOGITS \
	0x1u /* flag: the head computes this row's logits, the sampler draws */
#define STEP_ROW_FRONT \
	0x2u /* flag: only the program's front runs for the row (model_program.h); behind other rows of a full step \
	      * nothing of the row's decoder layers is read */
#define STEP_ROW_PADDED \
	0x20u /* headless prefill: fixed-capacity chunk, unused rows stay inactive   \
         */
/* with LOGITS: the step leaves the row's whole logits where its program puts them; a program whose head works out only
 * what the sampler needs (model_options.h's logits_on_flag) else keeps none */
#define STEP_ROW_WHOLE 0x10000u
#define STEP_ROW_FLAGS \
	0x1FFFFu /* every flag the driver takes (the cone's layers and the draft's positions included) */
/* A full step's prompt row (scheduler.c's prefill_cone_skip): CONE set, CONE_LAYERS(flags) of the decoder's layers
 * (from the model's first decoder layer on) have an output of the row that a later row or the head reads;
 * a later decoder layer's core and routed experts may leave the row alone (its output there is never read: the
 * cone); with CONE_TRUNKS too, the wide trunk products of a decoder layer after the row's last one past the first
 * (relaxed_linear_records.h: none of that layer's outputs or window rows of the row is read). Without CONE every layer
 * runs the row. */
#define STEP_ROW_CONE_TRUNKS 0x40u
#define STEP_ROW_CONE 0x80u
#define STEP_ROW_CONE_SHIFT 8u
#define STEP_ROW_CONE_MASK 0x1Fu
#define STEP_ROW_CONE_LAYERS(flags) \
	(((flags) >> STEP_ROW_CONE_SHIFT) & STEP_ROW_CONE_MASK)
/* Whether decoder_layer (its index from the decoder's first layer) may leave a row of these flags alone. */
#define STEP_ROW_CONE_SKIPS(flags, decoder_layer) \
	(((flags) & STEP_ROW_CONE) != 0 &&        \
	 (decoder_layer) >= STEP_ROW_CONE_LAYERS(flags))
/* And whether a wide trunk product that takes decoder_layer's cone (the layer before its own) may. */
#define STEP_ROW_CONE_TRUNK_SKIPS(flags, decoder_layer) \
	(((flags) & STEP_ROW_CONE_TRUNKS) != 0 &&       \
	 STEP_ROW_CONE_SKIPS(flags, decoder_layer))
#define STEP_ROW_IMAGE \
	0x10u /* a typed image-span position; uses VL bias and no Engram */
#define STEP_NO_TOKEN \
	(-1) /* the token of a row whose logits nobody asked for */
/* Speculative rounds: THIN admits one verifier, BATCH one per session. Every flagged row has LOGITS.
 * Each owner's last unproposed row is its anchor; later rows of that owner are PROPOSED, at most seven.
 * DRAFTS is on that anchor alone, with room for its next block. Session rows remain ascending and consecutive. */
#define STEP_ROW_PROPOSED \
	0x4u /* the row's token is a proposal: the verifying session's draw at the
                                                   row before it (position - 1, this step) verifies it */
#define STEP_ROW_DRAFTS \
	0x8u /* on the verifying session's anchor row: the draft segment runs and
                                                   proposes from the token this step accepts */
#define STEP_DRAFT_MOST \
	7u /* proposals of a round: a thin step's rows less the anchor */
/* On a THIN step's DRAFTS row: the positions of the block that its draft proposes, 1 to the program's; 0: the program's
 * (model_program.h's draft_positions). A shorter block costs the draft's rows it leaves out, and the round's proposals
 * behind it are zero. */
#define STEP_ROW_DRAFT_SHIFT 13u
#define STEP_ROW_DRAFT_MASK 7u
#define STEP_ROW_DRAFT_POSITIONS(flags) \
	(((flags) >> STEP_ROW_DRAFT_SHIFT) & STEP_ROW_DRAFT_MASK)
#define STEP_NO_SESSION UINT32_MAX
#define STEP_ROUND_BYTES 88u
#define STEP_DRAFT_VIEW_BYTES 32u /* a one-row step block: the block, one row */
#define STEP_DRAFT_RESULT_BYTES \
	32u /* a one-row result area, its 16-byte alignment kept */
#define STEP_BATCH_MAXIMUM_ROWS 64u
#define STEP_BATCH_MAXIMUM_SESSIONS 8u /* the ordinary BATCH menus */
#define STEP_BATCH_EXTENDED_SESSIONS \
	16u /* explicit verifier counts, two groups in one target step */
#define STEP_BATCH_MOST_SLOTS \
	32u /* the sessions a BATCH serve keeps open: its round tables and masks are indexed by session slot */
#define STEP_BATCH_SLAB_ROWS 8u
#define STEP_BATCH_SLAB_RESULT_BYTES \
	(STEP_RESULT_BYTES + STEP_BATCH_SLAB_ROWS * STEP_ROW_RESULT_BYTES)
#define STEP_BATCH_RESULT_SPAN_MOST 4096u
#define STEP_RESULT_SPAN_MOST \
	1024u /* a DRAFTS step's download: the result area to the round's end */

#define STEP_BLOCK_PADDED \
	1u /* inactive router picks carry the no-expert sentinel */

struct step_block {
	uint64_t sequence; /* of the step, from 1; the result repeats it */
	uint32_t row_count; /* 1 to the program's rows, 0 to drain; of a view, 0 or more */
	uint32_t flags; /* 0, or STEP_BLOCK_PADDED; empty views keep it */
};

struct step_row_record {
	int32_t position;
	int32_t token_id;
	uint32_t session_slot;
	uint32_t flags; /* STEP_ROW_* */
};

struct step_session {
	uint32_t seed[STEP_SESSION_SEED_WORDS]; /* low and high words: no alignment padding in the 20-byte wire
						   record */
	float temperature;
	float top_p;
	uint32_t top_k; /* 0: no truncation; ties retain lowest token IDs */
};

#ifdef __CUDACC__
#define STEP_INLINE static __host__ __device__ __forceinline__
#else
#define STEP_INLINE static inline
#endif
STEP_INLINE uint64_t step_session_seed(const struct step_session *settings)
{
	return (uint64_t)settings->seed[0] |
	       (uint64_t)settings->seed[STEP_SESSION_SEED_HIGH]
		       << STEP_SESSION_SEED_BITS;
}
STEP_INLINE struct step_session
step_session_make(uint64_t seed, float temperature, float top_p, uint32_t top_k)
{
	const struct step_session settings = {
		{ (uint32_t)seed, (uint32_t)(seed >> STEP_SESSION_SEED_BITS) },
		temperature,
		top_p,
		top_k
	};
	return settings;
}
#undef STEP_INLINE

struct step_result {
	uint64_t sequence;
	uint32_t row_count;
	uint32_t reserved_zero;
};

struct step_row_result {
	int32_t token_id;
	float logit; /* of the token, as the head computed it */
};

/* Of the verifying session (its DRAFTS row's), on the card that samples: sequence to reserved_zero written by
 * verify_matches_entry, proposals and confidence_logits by draft_confidence_entry (zeros from R on). */
struct step_round {
	uint64_t sequence; /* of the step it answers */
	uint32_t session_slot;
	uint32_t emitted_count; /* e: 1 .. k + 1 */
	int32_t anchor_position; /* C' = P + e: the draft block's first position */
	int32_t anchor_token; /* the target's draw y_e: the block's first token */
	uint32_t proposal_count; /* R */
	uint32_t reserved_zero;
	int32_t proposals[STEP_DRAFT_MOST]; /* for positions C' + 1 .. C' + R */
	float confidence_logits
		[STEP_DRAFT_MOST]; /* raw scores of the confidence head (REF:1100) */
};

RECORD_HAS(step_block, STEP_BLOCK_BYTES_VALUE);
RECORD_HAS(step_row_record, STEP_ROW_BYTES_VALUE);
RECORD_HAS(step_session, STEP_SESSION_BYTES);
RECORD_HAS(step_result, STEP_RESULT_BYTES);
RECORD_HAS(step_row_result, STEP_ROW_RESULT_BYTES);
RECORD_HAS(step_round, STEP_ROUND_BYTES);

#define LINEAR_MAXIMUM_ROWS \
	8u /* rows of one thin trunk launch (a group of a wide one); columns of
                                                     one job */
#define LINEAR_WIDE_MOST_ROWS \
	1024u /* ordinary piece size, a large split half may take STEP_HALF_MOST_ROWS */
#define EXPERT_JOB_BYTES 96u

/* One routed expert with every row of the batch that is routed to it: an entry of the job table of the two expert
 * kernels, which a launch reads at jobs_offset, 96 grid[1] bytes. The rows are the columns of the tensor-core
 * instruction, so the expert is read once whatever their number.
 *   - row_count is 0 to LINEAR_MAXIMUM_ROWS. A job of 0 rows is empty: nothing else of it is read, and
 *     its blocks read and write nothing more. A launch may so keep one grid for every number of routed experts.
 *   - Column c below row_count carries the pair pair_index[c] = row * pairs_per_row + slot, slot counting the
 *     routed experts of that row in ascending expert order, and its route weight. Every pair_index in use is below
 *     the launch's pair_count, and no pair stands in two columns of one launch. The entries from row_count on are
 *     not read; zero keeps a table's bytes the same in every run.
 *   - The three offsets are the expert's matrices, each stored as WEIGHT_FORMAT_E2M1_SCALED: gate and up
 *     of output_size by input_size of the gate-up record, down of the down record's. The gate-up kernel reads
 *     the first two whole (output_size * input_size / 2 + output_size * input_size / 32 bytes), down the third.
 *   - expert: the routed expert's index (the routers write it; the tensor-core MoE's mixed widths read it,
 *     exl3_tc_records.h; the other kernels do not). */
struct expert_job_record {
	uint64_t gate_offset;
	uint64_t up_offset;
	uint64_t down_offset;
	uint32_t row_count;
	uint32_t expert;
	uint32_t pair_index[LINEAR_MAXIMUM_ROWS];
	float route_weight[LINEAR_MAXIMUM_ROWS];
};

RECORD_HAS(expert_job_record, EXPERT_JOB_BYTES);

#endif
