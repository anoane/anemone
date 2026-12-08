/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * cli_capture_score.c: anemone capture's on-card stores. Contract: cli_capture_score.h.
 */
#include "cli_capture_score.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "engine/backend/backend_seam.h"

#define COMPACT_MAGIC "ANEMTOPK"
#define SCORES_MAGIC "ANEMSCOR"
#define MAGIC_BYTES 8u
#define FILE_VERSION 1u
#define HEADER_ZERO_BYTES 32u
#define POSITION_DOUBLES \
	4u /* logsumexp, golden_logprob, top1_margin, tail_logprob */
#define SCORE_DOUBLES 3u /* divergence, nll, logsumexp */
#define SCORE_IDS 2u /* the candidate's top 1, the reference's */

/* The header's words after its magic. */
enum header_word {
	WORD_VERSION,
	WORD_TOP_K,
	WORD_POSITIONS,
	WORD_VOCABULARY_SIZE,
	WORD_HEADER_BYTES,
	WORD_RESERVED,
	HEADER_WORDS
};

_Static_assert(MAGIC_BYTES + HEADER_WORDS * sizeof(uint32_t) +
			       HEADER_ZERO_BYTES ==
		       CAPTURE_FILE_HEADER_BYTES,
	       "golden_score.py's COMPACT_HEADER: <8s6I32x");

/* The sums of a landed row's parts: M, S and the tails scaled to M, the first largest logit, the counts. */
struct parts_total {
	double largest, sum, tail, log_sum;
	float top1_logit;
	uint32_t top1, non_finite;
};

uint32_t capture_compact_top_k(uint32_t vocabulary_size)
{
	return vocabulary_size < CAPTURE_SCORE_TOP_K ? vocabulary_size :
						       CAPTURE_SCORE_TOP_K;
}

uint64_t capture_compact_bytes(uint32_t positions, uint32_t vocabulary_size)
{
	return CAPTURE_FILE_HEADER_BYTES +
	       (uint64_t)positions *
		       (capture_compact_top_k(vocabulary_size) *
				(sizeof(int32_t) + sizeof(double)) +
			POSITION_DOUBLES * sizeof(double));
}

uint64_t capture_scores_bytes(uint32_t positions)
{
	return CAPTURE_FILE_HEADER_BYTES +
	       (uint64_t)positions * (SCORE_DOUBLES * sizeof(double) +
				      SCORE_IDS * sizeof(int32_t));
}

static void header_written(unsigned char *bytes, const char *magic,
			   uint32_t top_k, uint32_t positions,
			   uint32_t vocabulary_size)
{
	const uint32_t words[HEADER_WORDS] = { FILE_VERSION,
					       top_k,
					       positions,
					       vocabulary_size,
					       CAPTURE_FILE_HEADER_BYTES,
					       0 };
	memset(bytes, 0, CAPTURE_FILE_HEADER_BYTES);
	memcpy(bytes, magic, MAGIC_BYTES);
	memcpy(bytes + MAGIC_BYTES, words, sizeof(words));
}

/* One row's checks of read_compact; positions_out's row when it passes. */
static const char *compact_row_refusal(const unsigned char *bytes,
				       uint32_t rows, uint32_t top_k,
				       uint32_t vocabulary_size, uint32_t row,
				       struct capture_compact_position *own)
{
	const unsigned char *const ids = bytes + CAPTURE_FILE_HEADER_BYTES +
					 (size_t)row * top_k * sizeof(int32_t);
	const unsigned char *const logprobs =
		bytes + CAPTURE_FILE_HEADER_BYTES +
		(size_t)rows * top_k * sizeof(int32_t) +
		(size_t)row * top_k * sizeof(double);
	const unsigned char *const singles =
		bytes + CAPTURE_FILE_HEADER_BYTES +
		(size_t)rows * top_k * (sizeof(int32_t) + sizeof(double));
	double *const fields[POSITION_DOUBLES] = { &own->logsumexp,
						   &own->scored_logprob,
						   &own->top1_margin,
						   &own->tail_logprob };
	memcpy(own->top_ids, ids, top_k * sizeof(int32_t));
	memcpy(own->top_logprobs, logprobs, top_k * sizeof(double));
	for (uint32_t field = 0; field < POSITION_DOUBLES; field++)
		memcpy(fields[field],
		       singles + ((size_t)field * rows + row) * sizeof(double),
		       sizeof(double));
	double mass = 0.0;
	for (uint32_t rank = 0; rank < top_k; rank++) {
		const int32_t id = own->top_ids[rank];
		const double logprob = own->top_logprobs[rank];
		if (id < 0 || (uint32_t)id >= vocabulary_size)
			return "a top ID outside the vocabulary";
		for (uint32_t other = 0; other < rank; other++)
			if (own->top_ids[other] == id)
				return "a repeated top ID";
		if (!isfinite(logprob) || logprob > 0.0)
			return "an invalid top log probability";
		if (rank != 0 && !(own->top_logprobs[rank - 1u] > logprob ||
				   (own->top_logprobs[rank - 1u] == logprob &&
				    own->top_ids[rank - 1u] < id)))
			return "top IDs that are not highest first with ties by the lowest ID";
		mass += exp(logprob);
	}
	const double tail = own->tail_logprob;
	if (!isfinite(own->logsumexp) || !isfinite(own->scored_logprob) ||
	    !isfinite(own->top1_margin))
		return "a logsumexp, golden log probability or margin that is not finite";
	if (own->top1_margin < 0.0 || own->scored_logprob > 0.0)
		return "an invalid margin or golden log probability";
	if (isnan(tail) || (tail > 0.0 && !(isinf(tail) && tail < 0.0)))
		return "an invalid tail";
	mass += exp(tail);
	return fabs(mass - 1.0) <= CAPTURE_COMPACT_MASS_TOLERANCE ?
		       NULL :
		       "a row whose mass is not 1";
}

const char *capture_compact_read(const unsigned char *bytes, size_t count,
				 uint32_t rows, uint32_t vocabulary_size,
				 uint32_t kept,
				 struct capture_compact_position *positions_out)
{
	uint32_t words[HEADER_WORDS];
	unsigned char zeros[HEADER_ZERO_BYTES] = { 0 };
	const uint32_t top_k = capture_compact_top_k(vocabulary_size);
	if (bytes == NULL || positions_out == NULL || kept > rows ||
	    count < CAPTURE_FILE_HEADER_BYTES)
		return "shorter than the compact header";
	memcpy(words, bytes + MAGIC_BYTES, sizeof(words));
	if (memcmp(bytes, COMPACT_MAGIC, MAGIC_BYTES) != 0 ||
	    words[WORD_VERSION] != FILE_VERSION ||
	    words[WORD_HEADER_BYTES] != CAPTURE_FILE_HEADER_BYTES ||
	    words[WORD_RESERVED] != 0 ||
	    memcmp(bytes + CAPTURE_FILE_HEADER_BYTES - HEADER_ZERO_BYTES, zeros,
		   HEADER_ZERO_BYTES) != 0)
		return "not a version 1 compact reference";
	if (words[WORD_TOP_K] != top_k || words[WORD_POSITIONS] != rows ||
	    words[WORD_VOCABULARY_SIZE] != vocabulary_size)
		return "a header that disagrees with the case (top_k, positions, vocabulary_size)";
	if (count != capture_compact_bytes(rows, vocabulary_size))
		return "a size that is not its header's";
	const char *refusal = NULL;
	for (uint32_t row = 0; row < rows && refusal == NULL; row++) {
		struct capture_compact_position own = { 0 };
		refusal = compact_row_refusal(bytes, rows, top_k,
					      vocabulary_size, row, &own);
		if (refusal == NULL && row < kept)
			positions_out[row] = own;
	}
	return refusal;
}

/* M, S, the parts' tails, the first largest logit (parts in token order, each its own lowest among equals). */
static void parts_totalled(const struct capture_score_part *parts,
			   uint32_t part_count, struct parts_total *total)
{
	*total = (struct parts_total){ 0 };
	for (uint32_t part = 0; part < part_count; part++) {
		const struct capture_score_row *const row = parts[part].row;
		total->non_finite += row->non_finite;
		if (part == 0 || row->maximum > total->top1_logit) {
			total->top1_logit = row->maximum;
			total->top1 = parts[part].first_token + row->argmax;
		}
	}
	total->largest = (double)total->top1_logit;
	for (uint32_t part = 0; part < part_count; part++) {
		const struct capture_score_row *const row = parts[part].row;
		const double scale = exp((double)row->maximum - total->largest);
		total->sum += row->sum * scale;
		total->tail += row->tail_sum * scale;
	}
	total->log_sum = log(total->sum);
}

/* The part that holds token, or NULL. */
static const struct capture_score_part *
part_of(const struct capture_score_part *parts, uint32_t part_count,
	uint32_t token)
{
	for (uint32_t part = 0; part < part_count; part++)
		if (token >= parts[part].first_token &&
		    token - parts[part].first_token < parts[part].token_count)
			return &parts[part];
	return NULL;
}

/* Parts that tile the vocabulary in token order, each one row; the totals and the landed facts. */
static const char *parts_refusal(const struct capture_score_part *parts,
				 uint32_t part_count, uint32_t vocabulary_size,
				 struct parts_total *total,
				 struct capture_score_landed *landed_out)
{
	uint32_t next = 0;
	for (uint32_t part = 0; part < part_count; part++) {
		if (parts[part].row == NULL ||
		    parts[part].first_token != next ||
		    parts[part].token_count == 0 ||
		    parts[part].row->argmax >= parts[part].token_count ||
		    parts[part].row->chosen > CAPTURE_SCORE_TOP_K)
			return "parts that do not tile the vocabulary, or a part's row out of its range";
		next += parts[part].token_count;
	}
	if (part_count == 0 || part_count > BACKEND_MAXIMUM_CARDS ||
	    next != vocabulary_size)
		return "parts that do not tile the vocabulary, or a part's row out of its range";
	parts_totalled(parts, part_count, total);
	landed_out->top1 = total->top1;
	landed_out->non_finite = total->non_finite;
	memcpy(&landed_out->top1_bits, &total->top1_logit, sizeof(float));
	return total->non_finite != 0 ? "a logit is not finite" : NULL;
}

static double logprob_of(const struct parts_total *total, float logit)
{
	return ((double)logit - total->largest) - total->log_sum;
}

/* The scored token's log probability, from its part's gathered logit. */
static const char *scored_logprob(const struct capture_score_part *parts,
				  uint32_t part_count,
				  const struct parts_total *total,
				  uint32_t scored_token, double *logprob_out)
{
	const struct capture_score_part *const own =
		part_of(parts, part_count, scored_token);
	if (own == NULL)
		return "the scored token is in no part";
	*logprob_out =
		logprob_of(total, own->row->logits[CAPTURE_SCORE_SCORED]);
	return NULL;
}

const char *capture_compact_combined(const struct capture_score_part *parts,
				     uint32_t part_count,
				     uint32_t vocabulary_size,
				     uint32_t scored_token,
				     struct capture_compact_position *out,
				     struct capture_score_landed *landed_out)
{
	struct parts_total total = { 0 };
	const char *refusal = parts_refusal(parts, part_count, vocabulary_size,
					    &total, landed_out);
	const uint32_t top_k = capture_compact_top_k(vocabulary_size);
	uint32_t cursors[BACKEND_MAXIMUM_CARDS] = { 0 };
	float values[CAPTURE_SCORE_TOP_K] = { 0 };
	*out = (struct capture_compact_position){ 0 };
	for (uint32_t rank = 0; refusal == NULL && rank < top_k; rank++) {
		uint32_t best = part_count;
		for (uint32_t part = 0; part < part_count; part++) {
			const struct capture_score_row *const row =
				parts[part].row;
			if (cursors[part] >= row->chosen)
				continue;
			/* parts in token order: the first part among equals holds the lowest token */
			if (best == part_count ||
			    row->logits[cursors[part]] >
				    parts[best].row->logits[cursors[best]])
				best = part;
		}
		if (best == part_count) {
			refusal = "too few chosen tokens";
			break;
		}
		const struct capture_score_row *const row = parts[best].row;
		values[rank] = row->logits[cursors[best]];
		out->top_ids[rank] = (int32_t)(parts[best].first_token +
					       row->ids[cursors[best]]);
		out->top_logprobs[rank] = logprob_of(&total, values[rank]);
		cursors[best]++;
	}
	double scored = 0.0, tail = total.tail;
	refusal = refusal != NULL ? refusal :
				    scored_logprob(parts, part_count, &total,
						   scored_token, &scored);
	if (refusal != NULL)
		return refusal;
	/* the chosen tokens not kept join the parts' tails */
	for (uint32_t part = 0; part < part_count; part++)
		for (uint32_t place = cursors[part];
		     place < parts[part].row->chosen; place++)
			tail += exp((double)parts[part].row->logits[place] -
				    total.largest);
	out->logsumexp = total.largest + total.log_sum;
	out->scored_logprob = scored;
	out->top1_margin = top_k > 1u ? (double)values[0] - (double)values[1] :
					HUGE_VAL;
	out->tail_logprob = tail > 0.0 ? log(tail) - total.log_sum : -HUGE_VAL;
	return (uint32_t)out->top_ids[0] == total.top1 ?
		       NULL :
		       "the parts' largest logits disagree with their chosen tokens";
}

const char *
capture_scores_combined(const struct capture_score_part *parts,
			uint32_t part_count, uint32_t vocabulary_size,
			uint32_t scored_token,
			const struct capture_compact_position *reference,
			struct capture_score_position *out,
			struct capture_score_landed *landed_out)
{
	struct parts_total total = { 0 };
	const char *refusal = parts_refusal(parts, part_count, vocabulary_size,
					    &total, landed_out);
	const uint32_t top_k = capture_compact_top_k(vocabulary_size);
	double divergence = 0.0, scored = 0.0;
	for (uint32_t rank = 0; refusal == NULL && rank < top_k; rank++) {
		const struct capture_score_part *const own = part_of(
			parts, part_count, (uint32_t)reference->top_ids[rank]);
		if (own == NULL) {
			refusal = "a reference token is in no part";
			break;
		}
		const double golden = reference->top_logprobs[rank];
		divergence +=
			exp(golden) *
			(golden - logprob_of(&total, own->row->logits[rank]));
	}
	refusal = refusal != NULL ? refusal :
				    scored_logprob(parts, part_count, &total,
						   scored_token, &scored);
	const double golden_tail = reference->tail_logprob,
		     candidate_tail = total.tail > 0.0 ?
					      log(total.tail) - total.log_sum :
					      -HUGE_VAL;
	if (refusal == NULL && isfinite(golden_tail) &&
	    !isfinite(candidate_tail))
		refusal =
			"the candidate has no mass outside the reference's top tokens";
	if (refusal != NULL)
		return refusal;
	if (isfinite(golden_tail))
		divergence += exp(golden_tail) * (golden_tail - candidate_tail);
	*out = (struct capture_score_position){
		.divergence = divergence,
		.nll = -scored,
		.logsumexp = total.largest + total.log_sum,
		.top1 = total.top1,
		.reference_top1 = (uint32_t)reference->top_ids[0]
	};
	return NULL;
}

unsigned char *
capture_compact_file(const struct capture_compact_position *positions,
		     uint32_t count, uint32_t vocabulary_size,
		     size_t *count_out)
{
	const uint32_t top_k = capture_compact_top_k(vocabulary_size);
	const size_t bytes_count =
		(size_t)capture_compact_bytes(count, vocabulary_size);
	unsigned char *const bytes = malloc(bytes_count);
	if (bytes == NULL)
		return NULL;
	header_written(bytes, COMPACT_MAGIC, top_k, count, vocabulary_size);
	unsigned char *cursor = bytes + CAPTURE_FILE_HEADER_BYTES;
	for (uint32_t row = 0; row < count;
	     row++, cursor += top_k * sizeof(int32_t))
		memcpy(cursor, positions[row].top_ids, top_k * sizeof(int32_t));
	for (uint32_t row = 0; row < count;
	     row++, cursor += top_k * sizeof(double))
		memcpy(cursor, positions[row].top_logprobs,
		       top_k * sizeof(double));
	for (uint32_t field = 0; field < POSITION_DOUBLES; field++)
		for (uint32_t row = 0; row < count;
		     row++, cursor += sizeof(double)) {
			const double values[POSITION_DOUBLES] = {
				positions[row].logsumexp,
				positions[row].scored_logprob,
				positions[row].top1_margin,
				positions[row].tail_logprob
			};
			memcpy(cursor, &values[field], sizeof(double));
		}
	*count_out = bytes_count;
	return bytes;
}

unsigned char *
capture_scores_file(const struct capture_score_position *positions,
		    uint32_t count, uint32_t vocabulary_size, size_t *count_out)
{
	const size_t bytes_count = (size_t)capture_scores_bytes(count);
	unsigned char *const bytes = malloc(bytes_count);
	if (bytes == NULL)
		return NULL;
	header_written(bytes, SCORES_MAGIC,
		       capture_compact_top_k(vocabulary_size), count,
		       vocabulary_size);
	unsigned char *cursor = bytes + CAPTURE_FILE_HEADER_BYTES;
	for (uint32_t field = 0; field < SCORE_DOUBLES; field++)
		for (uint32_t row = 0; row < count;
		     row++, cursor += sizeof(double)) {
			const double values[SCORE_DOUBLES] = {
				positions[row].divergence, positions[row].nll,
				positions[row].logsumexp
			};
			memcpy(cursor, &values[field], sizeof(double));
		}
	for (uint32_t field = 0; field < SCORE_IDS; field++)
		for (uint32_t row = 0; row < count;
		     row++, cursor += sizeof(int32_t)) {
			const int32_t ids[SCORE_IDS] = {
				(int32_t)positions[row].top1,
				(int32_t)positions[row].reference_top1
			};
			memcpy(cursor, &ids[field], sizeof(int32_t));
		}
	*count_out = bytes_count;
	return bytes;
}
