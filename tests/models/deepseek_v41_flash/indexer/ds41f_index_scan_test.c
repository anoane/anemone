/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_index_scan_test: what ds41f_index_scan.c prepares, and the host reference of its kernels
 * (index_scan_reference.h). No card: a prepare function is arithmetic on a description, the arena is a number, the
 * handles are made up.
 *
 *   - ds41f_index_scan_kernels_prepare against a table that records what it is asked: all kernels, in the
 *     order of the members, of ds41f_index_scan with their record sizes; a missing argument, a table without
 *     kernel_prepare and a kernel_prepare that fails, each with its status, its error line and the handles untouched.
 *   - ds41f_index_scan_prepare at each ratio, at 1 and 8 rows, at the smallest context, 16,384 tokens and the
 *     most, and as a candidate source and reader: its launches (the candidates' for a source alone), every byte, as
 *     ds41f_index_scan_records.h states them, worked out here by hand, and their count.
 *   - A layer's keys held by four cards in turn (ds41f_index_share.h): each entry's card and place there and back, the
 *     entries a card has of every count, against a count by hand; the selection of the cards' 512 best each is the
 *     whole pool's, with a few scores that thousands of entries share; the two launches, every byte, and their
 *     refusals.
 *   - The span forms (--index_span_kernels): the four kernels asked and what a failure leaves; the launches of 64 rows
 *     by them, every byte the usual ones' but the kernels and the scan's shared memory; their refusals.
 *   - Each refusal of ds41f_index_scan.h and prepare_checks.h: INVALID_ARGUMENT, one error line that names the rule,
 *     the launches untouched. Every range once off the alignment, a byte short, leaving the arena; two ranges that
 *     share a byte; an arena a byte short of the last range.
 *   - The reference: every FP16 pattern back from its value; ties to even, the largest numbers and the subnormals by
 *     hand; order keys against the order of the values; the lane orders place every value once, and a few values
 *     at the bytes ds41f_geometry.h's formulas give them, worked out by hand; a score in each sum, a float32 tree that
 *     loses the 1 of 2^24 + 1 where double and the heads in order keep it, and two selections by hand, ties to the
 *     lowest position (and to the highest with the break).
 * A failure is one line on the standard output: the case, and what was expected of it.
 */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine/backend/backend_seam.h"
#include "support/log_expectation.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_share.h"
#include "models/deepseek_v41_flash/indexer/ds41f_index_scan_records.h"
#include "models/deepseek_v41_flash/ds41f_geometry.h"
#include "models/deepseek_v41_flash/tensors/ds41f_tensors.h"
#include "common/status.h"
#include "engine/program/step_records.h"
#include "support/host_memory_backend.h"
#include "ds41f_index_scan_reference.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define FIRST_RECORDED_HANDLE 40u
#define CLASS_80 ARITHMETIC_CLASS_SM_80 /* the class of the tables' card */
#define SCAN_HANDLE 7u
#define SELECT_HANDLE 9u
#define CANDIDATES_HANDLE 11u
#define SPLIT_FIRST_HANDLE 20u
#define SPLIT_CUT_HIGH_HANDLE 21u
#define SPLIT_HISTOGRAM_LOW_HANDLE 22u
#define SPLIT_CUT_LOW_HANDLE 23u
#define SPLIT_OUTPUT_HANDLE 24u
#define SCAN_RECORDS_HANDLE 25u
#define PICKS_HANDLE 26u
#define MERGE_HANDLE 27u
#define SPAN_SCAN_HANDLE 28u
#define SPAN_HISTOGRAM_HIGH_HANDLE 29u
#define SPAN_HISTOGRAM_LOW_HANDLE 30u
#define SPAN_OUTPUT_HANDLE 31u
#define SPAN_FORMS 2u /* by_span: 0 or 1 */
#define SPAN_KERNELS 4u /* the scan's, both histograms', the output's */
#define SPAN_SHARED_BYTES \
	(3u * 4u * DS41F_TILE_BYTES) /* three stages of four key tiles */
#define SHARES DS41F_KEY_SHARES
#define SHARE_KERNELS 3u /* picks, merge and ring */
#define SHARE_COUNTED_ENTRIES \
	200u /* counts up to here by hand: six turns of the cards and a part */
#define SHARE_SCORE_FIRST \
	0x3C00u /* a share case's scores: so few that thousands of entries tie at the cut */
#define SHARE_SCORES 7u
#define SHARE_HASH_FACTOR 2654435761u
#define SHARE_HASH_SHIFT 13u
#define SHARE_ROWS 5u
#define SHARE_FIRST_ROW 3u
#define KEY_RECORD_BYTES 68u /* an index key's FP4 record (--index_keys_fp4) */
#define KEY_FORMS 2u
#define SCORES_PER_WORD 2u
#define DEEP_SPLIT_MIDDLE_ROWS 16u
#define WIDE_LEGACY_ROWS 64u
#define CARD_MEMORY_BYTES 4096u
#define UNTOUCHED_BYTE 0xA5
#define CAPTURE_CAPACITY 2048u
#define ALIGNMENT LINEAR_OFFSET_ALIGNMENT_BYTES
#define SMALLEST_CONTEXT DS41F_CONTEXT_GRANULE
#define LARGEST_CONTEXT DS41F_CONTEXT_WITHOUT_CANDIDATES
#define SESSIONS 3u
#define SELECTED DS41F_SELECTED
#define HEADS DS41F_INDEX_HEADS
#define DIMS DS41F_INDEX_HEAD_DIMS
#define HALF_PATTERNS 65536u
#define HALF_NOT_A_NUMBER 0x7E00u
#define HALF_INFINITY 0x7C00u
#define HALF_LARGEST 0x7BFFu                    /* 65,504 */
#define HALF_ONE 0x3C00u
#define HALF_ONE_AND_TWO_PLACES 0x3C02u
#define HALF_TWO_SMALLEST 0x0002u               /* 2^-23 */
#define HALF_SIGN 0x8000u
#define HALF_PLACE_AT_ONE (-10)
#define HALF_SUBNORMAL_PLACE (-24)
#define OVERFLOW_AT 65520.0
#define BELOW_OVERFLOW 65519.0
#define THREE_HALF_PLACES 3.0                   /* 1.5 places: a tie to the even of two neighbours */
#define ORDER_STRIDE_FIRST 31u                  /* patterns compared with each other: one in 31 by one in 29 */
#define ORDER_STRIDE_SECOND 29u
#define HAND_KEYS 600u                          /* of a hand selection: above 512, so the cut is made */
#define HAND_TIES_FROM 300u                     /* the rising case: positions from here share the largest score */
/* The hand score: one key dim of 3; heads 0 .. 3 meet it at 1, 2, 1 and -1 with weights 2, 2, 0.5 and -1:
 * 2 * 3 + 2 * 6 + 0.5 * 3 + (-1) * 0 (the last dot is below 0) = 19.5. */
#define HAND_KEY_VALUE 3.0
#define HAND_DOUBLE 2.0
#define HAND_SCORE 19.5
#define BFLOAT16_TWO 0x4000u
#define BFLOAT16_HALF 0x3F00u
#define BFLOAT16_ONE 0x3F80u
#define BFLOAT16_MINUS_ONE 0xBF80u
#define BFLOAT16_TWO_TO_24 0x4B80u              /* 2^24: in float32, 2^24 + 1 rounds back to it (a tie to even) */
#define BFLOAT16_MINUS_TWO_TO_24 0xCB80u
enum hand_head { HAND_PLAIN, HAND_DOUBLED, HAND_HALVED, HAND_BELOW_ZERO };
/* The tree's hand case: every dot 1; head 0 weighs 2^24 and meets head 8's 1 in v_0, head 4's -2^24 meets them last. */
enum tree_head { TREE_LARGE = 0, TREE_LARGE_NEGATIVE = 4, TREE_ONE = 8 };
/* Lane orders by hand from ds41f_geometry.h: (head or key, dim) and the byte of its FP16 value. */
struct placed_by_hand {
    uint32_t vector;
    uint32_t dim;
    uint32_t byte_offset;
};
static const struct placed_by_hand queries_by_hand[] = {
    {9, 10, 92},        /* tile 0, step 0, g 1, register 3 (head 9 = 1 + 8), t 1 (dim 10 = 2 + 8): lane 5 */
    {30, 127, 8126},    /* tile 1, step 7, g 6, register 3, t 3, the second half: 15 x 512 + 27 x 16 + 12 + 2 */
};
static const struct placed_by_hand keys_by_hand[] = {
    {3, 0, 768}, {3, 8, 772}, {3, 17, 778},     /* key 3 at 768: run 0, step 0 slots 0 and 2, step 1 slot 1 */
    {5, 42, 1364},                              /* key 5 at 1,280: run 1 at 64, step 2 at 16, slot 2 */
    {7, 127, 2046},                             /* the last half of the tile */
};

/* Words of the error line of each rule. */
#define RULE_COUNTS "1 to 4096 rows; ratio 1 or 2"
#define RULE_SHARES "a share of 1 to 4"
#define RULE_ALIGNED "an offset is a multiple of"
#define RULE_ARENA "leaves the arena"
#define RULE_TOUCHED "the launches touch"
#define RULE_SHARED "share a byte"
#define RULE_KERNEL "is not prepared"
#define RULE_MISSING "a missing argument"

static int failures = 0;
static const char *context_text = "";
static char capture_path[] = "/tmp/anemone_index_scan_test_XXXXXX";
static int capture_descriptor = -1;             /* the temporary file that stands in for the error stream */
static int error_stream_descriptor = -1;        /* a duplicate of descriptor 2, kept to put it back */

static void expect(bool condition, const char *what)
{
    if (!condition) {
        (void)printf("FAILED: %s: %s\n", context_text, what);
        failures++;
    }
}

static void capture_begin(void)
{
    expect(capture_descriptor >= 0 && fflush(stderr) == 0 && ftruncate(capture_descriptor, 0) == 0 &&
               lseek(capture_descriptor, 0, SEEK_SET) == 0 && dup2(capture_descriptor, STDERR_FILENO) == STDERR_FILENO,
           "the error stream is pointed at the temporary file");
}

static void capture_end(char *text, size_t text_capacity)
{
    const bool is_open = capture_descriptor >= 0 && error_stream_descriptor >= 0 && fflush(stderr) == 0;
    const ssize_t byte_count =
	    is_open ? test_log_capture_read(capture_descriptor, text,
					    text_capacity) :
		      -1;
    expect(is_open && dup2(error_stream_descriptor, STDERR_FILENO) == STDERR_FILENO && byte_count >= 0,
           "the temporary file is read back and the error stream restored");
    text[byte_count >= 0 ? (size_t)byte_count : 0] = '\0';
}

static void expect_one_error_line_with(const char *text, const char *words, const char *what)
{
    if (!test_log_is_expected(text, words, true)) {
        (void)printf("FAILED: %s: %s: no single error line with \"%s\": \"%s\"\n", context_text, what, words, text);
        failures++;
    }
}

/* ---- the kernels of a card ---- */

struct kernel_asked {
    const char *kernel_file_name;
    const char *function_name;
    uint32_t argument_byte_count;
};
static struct kernel_asked kernels_asked[DS41F_INDEX_SCAN_KERNEL_COUNT];
static uint32_t asked_count = 0;
static uint32_t failing_call_number = 0;        /* counted from 1; 0: no call fails */

/* kernel_prepare of a table that records what it is asked and gives the handles FIRST_RECORDED_HANDLE and on. */
MUST_CHECK static result_status
recording_kernel_prepare(struct device_card *card, const char *kernel_file_name,
			 const char *function_name,
			 uint32_t argument_byte_count, uint32_t *kernel_out)
{
	if (card != NULL && asked_count < DS41F_INDEX_SCAN_KERNEL_COUNT) {
		kernels_asked[asked_count] =
			(struct kernel_asked){ kernel_file_name, function_name,
					       argument_byte_count };
	}
    asked_count++;
    if (asked_count == failing_call_number) {
	    return STATUS_DEVICE_ERROR;
    }
    *kernel_out = FIRST_RECORDED_HANDLE + asked_count - 1;
    return STATUS_OK;
}

static void test_kernels_prepare(void)
{
	static const struct backend_operations recording = {
		.name = "recording", .kernel_prepare = recording_kernel_prepare
	};
	static const struct backend_operations without_kernels = {
		.name = "no kernels"
	};
	static const char *const names[DS41F_INDEX_SCAN_KERNEL_COUNT] = {
		DS41F_KERNEL_INDEX_SCAN,	     DS41F_KERNEL_INDEX_SELECT,
		DS41F_KERNEL_INDEX_CANDIDATES,     DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_HIGH,
		DS41F_KERNEL_INDEX_SPLIT_CUT_HIGH, DS41F_KERNEL_INDEX_SPLIT_HISTOGRAM_LOW,
		DS41F_KERNEL_INDEX_SPLIT_CUT_LOW,  DS41F_KERNEL_INDEX_SPLIT_OUTPUT
	};
	static const uint32_t sizes[DS41F_INDEX_SCAN_KERNEL_COUNT] = {
		sizeof(struct ds41f_index_scan_arguments_record),
		sizeof(struct ds41f_index_select_arguments_record),
		sizeof(struct ds41f_index_candidates_arguments),
		sizeof(struct ds41f_index_split_arguments),
		sizeof(struct ds41f_index_split_arguments),
		sizeof(struct ds41f_index_split_arguments),
		sizeof(struct ds41f_index_split_arguments),
		sizeof(struct ds41f_index_split_arguments)
	};
	struct device_card *card = NULL;
	struct ds41f_index_scan_kernels kernels;
	struct ds41f_index_scan_kernels untouched;
	char logged[CAPTURE_CAPACITY];
	context_text = "the kernels of a card";
	memset(&untouched, UNTOUCHED_BYTE, sizeof(untouched));
	kernels = untouched;
	test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
	expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
						  &card) == STATUS_OK,
	       "a card opens");
	capture_begin();
	expect(ds41f_index_scan_kernels_prepare(NULL, card, CLASS_80, &kernels) ==
			       STATUS_INVALID_ARGUMENT &&
		       ds41f_index_scan_kernels_prepare(&without_kernels, card,
						  CLASS_80, &kernels) ==
			       STATUS_INVALID_ARGUMENT &&
		       ds41f_index_scan_kernels_prepare(&recording, NULL, CLASS_80,
						  &kernels) ==
			       STATUS_INVALID_ARGUMENT &&
		       ds41f_index_scan_kernels_prepare(&recording, card, CLASS_80,
						  NULL) ==
			       STATUS_INVALID_ARGUMENT,
	       "a missing argument or kernel_prepare is refused");
	capture_end(logged, sizeof(logged));
	expect(test_log_is_expected(logged, RULE_MISSING, false) &&
		       asked_count == 0,
	       "a refusal asks no kernel and says why");
	for (uint32_t kernel = 0; kernel < DS41F_INDEX_SCAN_KERNEL_COUNT; kernel++) {
		asked_count = 0;
		failing_call_number = kernel + 1u;
		capture_begin();
		expect(ds41f_index_scan_kernels_prepare(&recording, card, CLASS_80,
						  &kernels) ==
			       STATUS_DEVICE_ERROR,
		       "the status of a kernel_prepare that fails is the answer");
		capture_end(logged, sizeof(logged));
		expect(memcmp(&kernels, &untouched, sizeof(kernels)) == 0 &&
			       asked_count == failing_call_number,
		       "a failure leaves all handles untouched");
		expect_one_error_line_with(logged, names[kernel],
					   "the failure names its kernel");
	}
    failing_call_number = 0;
    asked_count = 0;
    expect(ds41f_index_scan_kernels_prepare(&recording, card, CLASS_80, &kernels) ==
			   STATUS_OK &&
		   kernels.scan ==
			   FIRST_RECORDED_HANDLE + DS41F_INDEX_SCAN_LAUNCH_SCAN &&
		   kernels.select ==
			   FIRST_RECORDED_HANDLE + DS41F_INDEX_SCAN_LAUNCH_SELECT &&
		   kernels.candidates ==
			   FIRST_RECORDED_HANDLE + DS41F_INDEX_SCAN_LAUNCH_CANDIDATES,
	   "the handles are given in the order of the members");
    expect(kernels.scan_records == BACKEND_NO_KERNEL &&
		   kernels.picks == BACKEND_NO_KERNEL &&
		   kernels.merge == BACKEND_NO_KERNEL,
	   "the scan of the keys' records and the shares' kernels are left unprepared");
    asked_count = 0;
    expect(ds41f_index_share_kernels_prepare(&recording, card, CLASS_80,
					     &kernels) == STATUS_OK &&
		   asked_count == SHARE_KERNELS &&
		   kernels.picks == FIRST_RECORDED_HANDLE &&
		   kernels.merge == FIRST_RECORDED_HANDLE + 1u &&
		   strcmp(kernels_asked[0].function_name,
			  DS41F_KERNEL_INDEX_PICKS) == 0 &&
		   kernels_asked[0].argument_byte_count ==
			   sizeof(struct ds41f_index_picks_arguments) &&
		   strcmp(kernels_asked[1].function_name,
			  DS41F_KERNEL_INDEX_MERGE) == 0 &&
		   kernels_asked[1].argument_byte_count ==
			   sizeof(struct ds41f_index_merge_arguments) &&
		   strcmp(kernels_asked[SHARE_KERNELS - 1u].function_name,
			  DS41F_KERNEL_INDEX_RING) == 0 &&
		   kernels_asked[SHARE_KERNELS - 1u].argument_byte_count ==
			   sizeof(struct ds41f_index_ring_arguments),
	   "the shares' kernels are asked with their records");
    asked_count = 0;
    expect(ds41f_index_scan_records_prepare(&recording, card,
					    ARITHMETIC_CLASS_SM_120_NATIVE,
					    &kernels) == STATUS_OK &&
		   asked_count == 1u &&
		   kernels.scan_records == FIRST_RECORDED_HANDLE &&
		   strcmp(kernels_asked[0].kernel_file_name,
			  DS41F_MODULE_INDEX_SCAN_NATIVE) == 0 &&
		   strcmp(kernels_asked[0].function_name,
			  DS41F_KERNEL_INDEX_SCAN_RECORDS) == 0 &&
		   kernels_asked[0].argument_byte_count ==
			   sizeof(struct ds41f_index_scan_arguments_record),
	   "it is asked of the class's module with the scan's record");
    asked_count = 0;
    expect(ds41f_index_scan_kernels_prepare(&recording, card, CLASS_80,
					    &kernels) == STATUS_OK,
	   "the kernels once more");
    for (uint32_t kernel = 0; kernel < DS41F_INDEX_SCAN_KERNEL_COUNT; kernel++) {
	    expect(strcmp(kernels_asked[kernel].kernel_file_name,
			  DS41F_MODULE_INDEX_SCAN) == 0 &&
			   strcmp(kernels_asked[kernel].function_name,
				  names[kernel]) == 0 &&
			   kernels_asked[kernel].argument_byte_count ==
				   sizes[kernel],
		   "each kernel is asked of its file with the size of its record");
    }
    for (uint32_t pass = 0; pass < DS41F_INDEX_SPLIT_LAUNCH_COUNT; pass++) {
	    expect(kernels.split[pass] ==
			   FIRST_RECORDED_HANDLE +
				   DS41F_INDEX_SCAN_LEGACY_LAUNCH_COUNT + pass,
		   "the split handles follow the legacy handles in pass order");
    }
    asked_count = 0;
    expect(ds41f_index_scan_kernels_prepare(&recording, card,
				      ARITHMETIC_CLASS_SM_120_NATIVE,
				      &kernels) == STATUS_OK &&
		   asked_count == DS41F_INDEX_SCAN_KERNEL_COUNT,
	   "native preparation gets every kernel");
    for (uint32_t kernel = 0; kernel < DS41F_INDEX_SCAN_KERNEL_COUNT; kernel++) {
	    expect(strcmp(kernels_asked[kernel].kernel_file_name,
			  DS41F_MODULE_INDEX_SCAN_NATIVE) == 0 &&
			   strcmp(kernels_asked[kernel].function_name,
				  names[kernel]) == 0 &&
			   kernels_asked[kernel].argument_byte_count ==
				   sizes[kernel],
		   "native preparation gets the same ABI from the native module");
    }
    test_host_memory_backend.card_close(card, 0);
}

/* ds41f_index_span_kernels_prepare: four kernels of the reference module, each with the record of the one whose place
 * it takes, and the split's own cuts; a missing argument or a class without the forms is refused, and a failure
 * leaves the handles as they were. */
static void test_span_kernels_prepare(void)
{
	static const struct backend_operations recording = {
		.name = "recording", .kernel_prepare = recording_kernel_prepare
	};
	static const struct kernel_asked expected[SPAN_KERNELS] = {
		{ DS41F_MODULE_INDEX_SCAN, DS41F_KERNEL_INDEX_SPAN_SCAN,
		  sizeof(struct ds41f_index_scan_arguments_record) },
		{ DS41F_MODULE_INDEX_SCAN,
		  DS41F_KERNEL_INDEX_SPAN_HISTOGRAM_HIGH,
		  sizeof(struct ds41f_index_split_arguments) },
		{ DS41F_MODULE_INDEX_SCAN,
		  DS41F_KERNEL_INDEX_SPAN_HISTOGRAM_LOW,
		  sizeof(struct ds41f_index_split_arguments) },
		{ DS41F_MODULE_INDEX_SCAN, DS41F_KERNEL_INDEX_SPAN_OUTPUT,
		  sizeof(struct ds41f_index_split_arguments) }
	};
	struct device_card *card = NULL;
	struct ds41f_index_scan_kernels kernels, before;
	char logged[CAPTURE_CAPACITY];
	context_text = "the span forms of a card";
	test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
	expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
						  &card) == STATUS_OK,
	       "a card opens");
	asked_count = 0;
	expect(ds41f_index_scan_kernels_prepare(&recording, card, CLASS_80,
						&kernels) == STATUS_OK,
	       "the scan's kernels before them");
	before = kernels;
	expect(kernels.span_scan == BACKEND_NO_KERNEL,
	       "the span forms are left unprepared");
	for (uint32_t stage = 0; stage < DS41F_INDEX_SPLIT_LAUNCH_COUNT;
	     stage++)
		expect(kernels.span_split[stage] == BACKEND_NO_KERNEL,
		       "the span forms of the selection are left unprepared");
	asked_count = 0;
	capture_begin();
	expect(ds41f_index_span_kernels_prepare(NULL, card, CLASS_80,
						&kernels) ==
			       STATUS_INVALID_ARGUMENT &&
		       ds41f_index_span_kernels_prepare(&recording, NULL,
							CLASS_80, &kernels) ==
			       STATUS_INVALID_ARGUMENT &&
		       ds41f_index_span_kernels_prepare(&recording, card,
							CLASS_80, NULL) ==
			       STATUS_INVALID_ARGUMENT &&
		       ds41f_index_span_kernels_prepare(
			       &recording, card, ARITHMETIC_CLASS_SM_120_NATIVE,
			       &kernels) == STATUS_INVALID_ARGUMENT,
	       "a missing argument and a card without the forms are refused");
	capture_end(logged, sizeof(logged));
	expect(test_log_is_expected(logged, "a card without them", false) &&
		       asked_count == 0,
	       "a refusal asks no kernel and says why");
	for (uint32_t kernel = 0; kernel < SPAN_KERNELS; kernel++) {
		asked_count = 0;
		failing_call_number = kernel + 1u;
		capture_begin();
		expect(ds41f_index_span_kernels_prepare(&recording, card,
							CLASS_80, &kernels) ==
			       STATUS_DEVICE_ERROR,
		       "the status of a kernel_prepare that fails is the answer");
		capture_end(logged, sizeof(logged));
		expect(memcmp(&kernels, &before, sizeof(kernels)) == 0 &&
			       asked_count == failing_call_number,
		       "a failure leaves all handles untouched");
		expect_one_error_line_with(logged,
					   expected[kernel].function_name,
					   "the failure names its kernel");
	}
	failing_call_number = 0;
	asked_count = 0;
	expect(ds41f_index_span_kernels_prepare(&recording, card, CLASS_80,
						&kernels) == STATUS_OK &&
		       asked_count == SPAN_KERNELS,
	       "the span forms are asked once each");
	for (uint32_t kernel = 0; kernel < SPAN_KERNELS; kernel++)
		expect(strcmp(kernels_asked[kernel].kernel_file_name,
			      expected[kernel].kernel_file_name) == 0 &&
			       strcmp(kernels_asked[kernel].function_name,
				      expected[kernel].function_name) == 0 &&
			       kernels_asked[kernel].argument_byte_count ==
				       expected[kernel].argument_byte_count,
		       "each is asked of the scan's file with the size of its record");
	uint32_t handle = FIRST_RECORDED_HANDLE;
	before.span_scan = handle++;
	before.span_split[DS41F_INDEX_SPLIT_HISTOGRAM_HIGH] = handle++;
	before.span_split[DS41F_INDEX_SPLIT_CUT_HIGH] =
		before.split[DS41F_INDEX_SPLIT_CUT_HIGH];
	before.span_split[DS41F_INDEX_SPLIT_HISTOGRAM_LOW] = handle++;
	before.span_split[DS41F_INDEX_SPLIT_CUT_LOW] =
		before.split[DS41F_INDEX_SPLIT_CUT_LOW];
	before.span_split[DS41F_INDEX_SPLIT_OUTPUT] = handle;
	expect(memcmp(&kernels, &before, sizeof(kernels)) == 0,
	       "the forms' handles, the split's own cuts, and every other handle as it was");
	test_host_memory_backend.card_close(card, 0);
}

/* ---- the launches ---- */

static const struct ds41f_index_scan_kernels made_up_kernels = {
	.scan = SCAN_HANDLE,
	.select = SELECT_HANDLE,
	.candidates = CANDIDATES_HANDLE,
	.split = { SPLIT_FIRST_HANDLE, SPLIT_CUT_HIGH_HANDLE,
		   SPLIT_HISTOGRAM_LOW_HANDLE, SPLIT_CUT_LOW_HANDLE,
		   SPLIT_OUTPUT_HANDLE },
	.scan_records = SCAN_RECORDS_HANDLE,
	.picks = PICKS_HANDLE,
	.merge = MERGE_HANDLE,
	.span_scan = SPAN_SCAN_HANDLE,
	.span_split = { SPAN_HISTOGRAM_HIGH_HANDLE, SPLIT_CUT_HIGH_HANDLE,
			SPAN_HISTOGRAM_LOW_HANDLE, SPLIT_CUT_LOW_HANDLE,
			SPAN_OUTPUT_HANDLE }
};

/* The next range of byte_count bytes from *end, which moves on to the next multiple of the alignment. */
static struct linear_range next_range(uint64_t *end, uint64_t byte_count)
{
	const struct linear_range range = { *end, byte_count };
	*end += (byte_count + ALIGNMENT - 1u) / ALIGNMENT * ALIGNMENT;
	return range;
}

/* A description every rule accepts in a candidate role, its ranges one behind another from 0; *arena_out: where
 * the last one ends. A role holds the candidates' range, a reader scores 16,384 entries a row. */
static struct ds41f_index_scan_description
valid_description_of_role(uint32_t rows, uint32_t ratio, uint32_t context,
			  uint32_t role, uint64_t *arena_out)
{
    const uint32_t entries = context / ratio;
    const uint32_t row_scores = role == DS41F_INDEX_CANDIDATES_READER ?
					DS41F_CONTEXT_WITHOUT_CANDIDATES :
					entries;
    const uint64_t stride =
	    (uint64_t)entries / DS41F_KEYS_PER_TILE * DS41F_TILE_BYTES;
    uint64_t end = 0;
    struct ds41f_index_scan_description description = { .context_token_limit =
							  context,
						  .session_capacity = SESSIONS,
						  .ratio = ratio,
						  .row_count = rows,
						  .candidate_role = role };
    description.step =
	    next_range(&end, STEP_BLOCK_BYTES_VALUE +
				     (uint64_t)rows * STEP_ROW_BYTES_VALUE);
    description.keys = next_range(&end, SESSIONS * stride);
    description.queries =
	    next_range(&end, (uint64_t)rows * DS41F_INDEX_QUERIES_ROW_BYTES);
    description.weights =
	    next_range(&end, (uint64_t)rows * DS41F_INDEX_WEIGHTS_ROW_BYTES);
    description.scores =
	    next_range(&end, (uint64_t)rows * row_scores * DS41F_INDEX_SCORE_BYTES);
    if ((rows <= DS41F_INDEX_SPLIT_MAX_ROWS ||
	 (rows <= DS41F_INDEX_SPLIT_DEEP_MAX_ROWS &&
	  row_scores >= DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES)) &&
	row_scores >= DS41F_INDEX_SPLIT_MIN_ENTRIES) {
	    (void)next_range(&end, (uint64_t)rows * DS41F_INDEX_SPLIT_ROW_BYTES);
    }
    description.selection =
	    next_range(&end, (uint64_t)rows * DS41F_SELECTION_ROW_BYTES);
    *arena_out = description.selection.byte_offset + description.selection.byte_count;
    if (role != DS41F_INDEX_CANDIDATES_NONE) {
	    description.candidates = next_range(
		    &end, (uint64_t)rows * DS41F_CANDIDATES_ROW_BYTES);
	    *arena_out = description.candidates.byte_offset +
			 description.candidates.byte_count;
    }
    return description;
}

/* The same of no candidate role. */
static struct ds41f_index_scan_description valid_description(uint32_t rows,
						       uint32_t ratio,
						       uint32_t context,
						       uint64_t *arena_out)
{
	return valid_description_of_role(rows, ratio, context,
					 DS41F_INDEX_CANDIDATES_NONE, arena_out);
}

/* The split ABI, independently spelled out: the cuts reduce one row, the other passes partition its positions. */
static void
expected_split_launches(const struct ds41f_index_scan_description *description,
			bool is_block, struct kernel_launch *launches)
{
	const struct ds41f_index_split_arguments record = {
		.step_offset = description->step.byte_offset,
		.scores_offset = description->scores.byte_offset,
		.output_offset = is_block ?
					 description->candidates.byte_offset :
					 description->selection.byte_offset,
		.candidates_offset = DS41F_INDEX_NO_CANDIDATES,
		.scratch_offset = description->scores.byte_offset +
				  description->scores.byte_count,
		.context_token_limit = description->context_token_limit,
		.ratio = description->ratio,
		.segments = DS41F_INDEX_SPLIT_SEGMENTS,
		.is_block = is_block ? 1u : 0u,
		.key_share = description->key_share
	};
	for (uint32_t pass = 0; pass < DS41F_INDEX_SPLIT_LAUNCH_COUNT; pass++) {
		struct kernel_launch *const launch = &launches[pass];
		memset(launch, 0, sizeof(*launch));
		launch->kernel = made_up_kernels.split[pass];
		launch->grid[0] = description->row_count;
		launch->grid[1] = launch->kernel == SPLIT_CUT_HIGH_HANDLE ||
						  launch->kernel ==
							  SPLIT_CUT_LOW_HANDLE ?
					  1u :
					  DS41F_INDEX_SPLIT_SEGMENTS;
		launch->grid[LAUNCH_DIMENSIONS - 1u] = 1;
		launch->block[0] = DS41F_INDEX_SPLIT_THREADS;
		launch->block[1] = 1;
		launch->block[LAUNCH_DIMENSIONS - 1u] = 1;
		launch->argument_byte_count = sizeof(record);
		memcpy(launch->argument, &record, sizeof(record));
	}
}

/* The entries whose keys a card holds of a session's: with a share, a tile of each turn of the cards */
static uint32_t held_entries(uint32_t entries, uint32_t key_share)
{
	const uint32_t turn = DS41F_KEYS_PER_TILE * DS41F_KEY_SHARES;
	return key_share == 0 ?
		       entries :
		       (entries + turn - 1u) / turn * DS41F_KEYS_PER_TILE;
}

/* The launches of a description, by hand: the records in the order of their members, the key tiles of a session
 * one behind another (ds41f_geometry.h); the candidates' launch for a source alone. Their count. */
static uint32_t
expected_launches(const struct ds41f_index_scan_description *description,
		  struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT])
{
	const bool is_reader = description->candidate_role ==
			       DS41F_INDEX_CANDIDATES_READER;
	const bool is_source = description->candidate_role ==
			       DS41F_INDEX_CANDIDATES_SOURCE;
	const uint32_t entries = held_entries(description->context_token_limit /
						      description->ratio,
					      description->key_share);
	const uint32_t row_scores =
		is_reader ? DS41F_CONTEXT_WITHOUT_CANDIDATES : entries;
	const uint32_t segments =
		(row_scores / DS41F_KEYS_PER_TILE + DS41F_INDEX_SEGMENT_TILES - 1u) /
		DS41F_INDEX_SEGMENT_TILES;
	const uint64_t stride = description->key_records != 0 ?
					(uint64_t)entries * KEY_RECORD_BYTES :
					(uint64_t)entries /
						DS41F_KEYS_PER_TILE *
						DS41F_TILE_BYTES;
	const uint64_t candidates =
		is_reader ? description->candidates.byte_offset :
			    DS41F_INDEX_NO_CANDIDATES;
	const struct ds41f_index_scan_arguments_record scan = {
		description->step.byte_offset,
		description->keys.byte_offset,
		stride,
		description->queries.byte_offset,
		description->weights.byte_offset,
		description->scores.byte_offset,
		candidates,
		row_scores,
		description->ratio,
		description->context_token_limit,
		description->session_capacity,
		0,
		description->row_count,
		description->key_share,
		0
	};
	const struct ds41f_index_select_arguments_record select = {
		description->step.byte_offset,
		description->scores.byte_offset,
		description->selection.byte_offset,
		candidates,
		description->context_token_limit,
		description->ratio,
		0,
		description->key_share
	};
	const struct ds41f_index_candidates_arguments kept = {
		description->step.byte_offset,
		description->scores.byte_offset,
		description->candidates.byte_offset,
		entries,
		description->context_token_limit,
		0,
		0
	};
	const void *const records[DS41F_INDEX_SCAN_LAUNCH_COUNT] = { &scan, &select,
							       &kept };
	const uint32_t record_sizes[DS41F_INDEX_SCAN_LAUNCH_COUNT] = {
		(uint32_t)sizeof(scan), (uint32_t)sizeof(select),
		(uint32_t)sizeof(kept)
	};
	const uint32_t handles[DS41F_INDEX_SCAN_LAUNCH_COUNT] = {
		description->key_records != 0 ? SCAN_RECORDS_HANDLE :
						SCAN_HANDLE,
		SELECT_HANDLE, CANDIDATES_HANDLE
	};
	const uint32_t count = is_source ? DS41F_INDEX_SCAN_LEGACY_LAUNCH_COUNT :
					   DS41F_INDEX_SCAN_LAUNCH_CANDIDATES;
	memset(launches, UNTOUCHED_BYTE,
	       DS41F_INDEX_SCAN_LAUNCH_COUNT * sizeof(*launches));
	memset(launches, 0, count * sizeof(*launches));
	for (uint32_t launch = 0; launch < count; launch++) {
		const bool is_scan = launch == DS41F_INDEX_SCAN_LAUNCH_SCAN;
		struct kernel_launch *const made = &launches[launch];
		made->kernel = handles[launch];
		made->grid[0] = is_scan && !is_reader ?
					(description->row_count +
					 DS41F_INDEX_GROUP_ROWS - 1u) /
						DS41F_INDEX_GROUP_ROWS :
					description->row_count;
		made->grid[1] = is_scan ? segments : 1u;
		made->grid[LAUNCH_DIMENSIONS - 1u] = 1;
		made->block[0] = is_scan ? DS41F_INDEX_SCAN_THREADS :
					   DS41F_INDEX_SELECT_THREADS_VALUE;
		made->block[1] = 1;
		made->block[LAUNCH_DIMENSIONS - 1u] = 1;
		made->dynamic_shared_byte_count =
			is_scan ? DS41F_INDEX_QUERIES_ROW_BYTES : 0u;
		made->argument_byte_count = record_sizes[launch];
		memcpy(made->argument, records[launch],
		       made->argument_byte_count);
	}
	if ((description->row_count <= DS41F_INDEX_SPLIT_MAX_ROWS ||
	     (description->row_count <= DS41F_INDEX_SPLIT_DEEP_MAX_ROWS &&
	      row_scores >= DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES)) &&
	    row_scores >= DS41F_INDEX_SPLIT_MIN_ENTRIES) {
		const struct kernel_launch legacy_candidates =
			launches[DS41F_INDEX_SCAN_LAUNCH_CANDIDATES];
		memset(&launches[1], UNTOUCHED_BYTE,
		       (DS41F_INDEX_SCAN_LAUNCH_COUNT - 1u) * sizeof(*launches));
		expected_split_launches(description, false, &launches[1]);
		uint32_t split_count = 1u + DS41F_INDEX_SPLIT_LAUNCH_COUNT;
		if (is_source) {
			if (entries >= DS41F_INDEX_SPLIT_MIN_CANDIDATE_ENTRIES) {
				expected_split_launches(description, true,
							&launches[split_count]);
				split_count += DS41F_INDEX_SPLIT_LAUNCH_COUNT;
			} else {
				launches[split_count++] = legacy_candidates;
			}
		}
		return split_count;
	}
    return count;
}

/* One accepted description: its launches every byte, those it does not have untouched, and their count. */
static void
expect_form_accepted(const struct ds41f_index_scan_description *description,
		     uint64_t arena)
{
	struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	struct kernel_launch expected[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	uint32_t count = 0;
	memset(launches, UNTOUCHED_BYTE, sizeof(launches));
	const uint32_t expected_count =
		expected_launches(description, expected);
	expect(ds41f_index_scan_prepare(description, arena, &made_up_kernels,
				  launches, &count) == STATUS_OK &&
		       count == expected_count &&
		       memcmp(launches, expected, sizeof(launches)) == 0,
	       "the launches are the records' table, every byte, and no more (the arena ends at the last byte)");
}

/* A description and the same of keys' FP4 records, whose range holds their bytes and no more. */
static void
expect_accepted(const struct ds41f_index_scan_description *description,
		uint64_t arena)
{
	expect_form_accepted(description, arena);
	struct ds41f_index_scan_description records = *description;
	records.key_records = 1;
	records.keys.byte_count =
		(uint64_t)records.session_capacity *
		(records.context_token_limit / records.ratio) *
		KEY_RECORD_BYTES;
	expect_form_accepted(&records, arena);
}

static void test_accepted(void)
{
	static const uint32_t ratios[] = { DS41F_DIRECT_RATIO,
					   DS41F_POOLED_RATIO };
	static const uint32_t rows[] = { 1,
					 LINEAR_MAXIMUM_ROWS,
					 LINEAR_MAXIMUM_ROWS + 1u,
					 DEEP_SPLIT_MIDDLE_ROWS,
					 DS41F_INDEX_SPLIT_DEEP_MAX_ROWS,
					 DS41F_INDEX_SPLIT_DEEP_MAX_ROWS + 1u,
					 WIDE_LEGACY_ROWS,
					 STEP_WIDE_MOST_ROWS };
	static const uint32_t contexts[] = {
		SMALLEST_CONTEXT,
		LARGEST_CONTEXT,
		DS41F_INDEX_SPLIT_MIN_ENTRIES,
		DS41F_INDEX_SPLIT_MIN_CANDIDATE_ENTRIES - DS41F_CONTEXT_GRANULE,
		DS41F_INDEX_SPLIT_MIN_CANDIDATE_ENTRIES,
		DS41F_INDEX_SPLIT_MIN_CANDIDATE_ENTRIES + DS41F_CONTEXT_GRANULE,
		DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES - DS41F_CONTEXT_GRANULE,
		DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES,
		DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES + DS41F_CONTEXT_GRANULE,
		DS41F_CONTEXT_MOST
	};
	static const uint32_t roles[] = { DS41F_INDEX_CANDIDATES_SOURCE,
					  DS41F_INDEX_CANDIDATES_READER };
	context_text = "the launches of an accepted description";
	for (size_t row = 0; row < COUNT_OF(rows); row++) {
		for (size_t context = 0; context < COUNT_OF(contexts);
		     context++) {
			uint64_t arena = 0;
			for (size_t ratio = 0; ratio < COUNT_OF(ratios);
			     ratio++) {
				const struct ds41f_index_scan_description description =
					valid_description(rows[row],
							  ratios[ratio],
							  contexts[context],
							  &arena);
				expect_accepted(&description, arena);
			}
			/* the last share of a layer's keys: its own tiles, places and scores alone */
			struct ds41f_index_scan_description share =
				valid_description(rows[row], DS41F_POOLED_RATIO,
						  contexts[context], &arena);
			const uint64_t held = held_entries(
				contexts[context] / DS41F_POOLED_RATIO,
				DS41F_KEY_SHARES);
			share.key_share = DS41F_KEY_SHARES;
			share.keys.byte_count =
				SESSIONS * held * DS41F_KEY_BYTES;
			share.scores.byte_count =
				rows[row] * held * DS41F_INDEX_SCORE_BYTES;
			expect_accepted(&share, arena);
			for (size_t role = 0; role < COUNT_OF(roles); role++) {
				const struct ds41f_index_scan_description description =
					valid_description_of_role(
						rows[row], DS41F_DIRECT_RATIO,
						contexts[context], roles[role],
						&arena);
				expect_accepted(&description, arena);
			}
		}
    }
}

/* The rows of a span's scan launch by its scratch: whole slabs, at most the span; one byte short of a slab more: that
 * slab is left out. With the most entries (layer 20 at 1M) and with the candidate readers' extent. */
static void test_span_rows(void)
{
	context_text = "the rows of a span's scan launch";
	static const uint64_t entries[] = { DS41F_CONTEXT_MOST,
					    DS41F_CONTEXT_WITHOUT_CANDIDATES };
	for (size_t at = 0; at < COUNT_OF(entries); at++) {
		const uint64_t row_bytes =
			ds41f_index_score_row_bytes(entries[at]);
		for (uint32_t held = 0;
		     held <= DS41F_SPAN_ROWS + LINEAR_MAXIMUM_ROWS;
		     held += LINEAR_MAXIMUM_ROWS) {
			const uint32_t taken =
				held < DS41F_SPAN_ROWS ? held : DS41F_SPAN_ROWS;
			expect(ds41f_index_span_rows(held * row_bytes,
						     entries[at],
						     DS41F_SPAN_ROWS) == taken,
			       "whole slabs of the scratch, at most the span");
			expect(ds41f_index_span_rows(
				       (held + LINEAR_MAXIMUM_ROWS) *
						       row_bytes -
					       1u,
				       entries[at], DS41F_SPAN_ROWS) == taken,
			       "a byte short of a slab leaves the slab out");
		}
	}
}

/* step_row_first and split_rows (index_span's launches over a span of a view's slabs): a span of 64 rows from row 8
 * of a split shape (8 rows' rule) takes the split selection with its annex behind its scores, every record's
 * row_first the first row, the step read up to its last row; a span past the most rows is refused. */
#define OFFSET_FIRST_ROW 8u
#define OFFSET_SPAN_ROWS 64u
static void test_offset_rows(void)
{
    context_text = "a span of a view's rows from a row on";
    const uint32_t rows = OFFSET_SPAN_ROWS, context = DS41F_INDEX_SPLIT_MIN_ENTRIES;
    const uint64_t stride =
	    (uint64_t)context / DS41F_KEYS_PER_TILE * DS41F_TILE_BYTES;
    uint64_t end = 0;
    struct ds41f_index_scan_description description = {
	    .context_token_limit = context,
	    .session_capacity = SESSIONS,
	    .ratio = DS41F_DIRECT_RATIO,
	    .row_count = rows,
	    .step_row_first = OFFSET_FIRST_ROW,
	    .split_rows = LINEAR_MAXIMUM_ROWS
    };
    description.step = next_range(
	    &end, STEP_BLOCK_BYTES_VALUE + (uint64_t)(OFFSET_FIRST_ROW + rows) *
						   STEP_ROW_BYTES_VALUE);
    description.keys = next_range(&end, SESSIONS * stride);
    description.queries =
	    next_range(&end, (uint64_t)rows * DS41F_INDEX_QUERIES_ROW_BYTES);
    description.weights =
	    next_range(&end, (uint64_t)rows * DS41F_INDEX_WEIGHTS_ROW_BYTES);
    description.scores =
	    next_range(&end, (uint64_t)rows * context * DS41F_INDEX_SCORE_BYTES);
    (void)next_range(&end, (uint64_t)rows * DS41F_INDEX_SPLIT_ROW_BYTES);
    description.selection =
	    next_range(&end, (uint64_t)rows * DS41F_SELECTION_ROW_BYTES);
    const uint64_t arena = description.selection.byte_offset + description.selection.byte_count;
    struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
    uint32_t count = 0;
    expect(ds41f_index_scan_prepare(&description, arena, &made_up_kernels, launches,
			      &count) == STATUS_OK &&
		   count == 1u + DS41F_INDEX_SPLIT_LAUNCH_COUNT,
	   "a span of a split shape takes the scan and the split selection");
    struct ds41f_index_scan_arguments_record scan;
    memcpy(&scan, launches[DS41F_INDEX_SCAN_LAUNCH_SCAN].argument, sizeof(scan));
    expect(scan.row_first == OFFSET_FIRST_ROW && scan.row_count == rows &&
		   launches[DS41F_INDEX_SCAN_LAUNCH_SCAN].grid[0] ==
			   (rows + DS41F_INDEX_GROUP_ROWS - 1u) /
				   DS41F_INDEX_GROUP_ROWS,
	   "the scan's record takes the span's first row and rows, its grid the span's groups of rows (no candidates)");
    for (uint32_t launch = 1;
	 launch < count && launch < DS41F_INDEX_SCAN_LAUNCH_COUNT; launch++) {
	    struct ds41f_index_split_arguments split;
	    memcpy(&split, launches[launch].argument, sizeof(split));
	    expect(split.row_first == OFFSET_FIRST_ROW &&
			   launches[launch].grid[0] == rows &&
			   split.scratch_offset ==
				   description.scores.byte_offset +
					   description.scores.byte_count,
		   "each split launch takes the span's first row and the annex behind its scores");
    }
    description.step_row_first = STEP_WIDE_MOST_ROWS - rows + 1u;
    count = 0;
    expect(ds41f_index_scan_prepare(&description, UINT64_MAX, &made_up_kernels,
			      launches, &count) == STATUS_INVALID_ARGUMENT,
	   "a span past the most rows is refused");
}

#define POOLED_SEGMENTS \
	4096u /* 16 key tiles each, at the largest context and ratio 2 */
#define DIRECT_SEGMENTS 8192u /* at ratio 1 */
#define READER_SEGMENTS 128u /* of a candidate reader's 16,384 entries */
#define CUT_SEGMENTS 256u
/* most_segments (--index_scan_segments): the scan's grid holds at most so many segments, every other byte of the
 * launches stays; a cap at or above the context's own count and a candidate reader's change nothing. */
static void test_most_segments(void)
{
	static const struct {
		uint32_t rows, ratio, context, role, most, expected;
	} cases[] = {
		{ OFFSET_SPAN_ROWS, DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST,
		  DS41F_INDEX_CANDIDATES_NONE, 0, POOLED_SEGMENTS },
		{ OFFSET_SPAN_ROWS, DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST,
		  DS41F_INDEX_CANDIDATES_NONE, CUT_SEGMENTS, CUT_SEGMENTS },
		{ LINEAR_MAXIMUM_ROWS, DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST,
		  DS41F_INDEX_CANDIDATES_SOURCE, CUT_SEGMENTS, CUT_SEGMENTS },
		{ 1, DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST,
		  DS41F_INDEX_CANDIDATES_NONE, DIRECT_SEGMENTS - 1u,
		  DIRECT_SEGMENTS - 1u },
		{ 1, DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST,
		  DS41F_INDEX_CANDIDATES_NONE, DIRECT_SEGMENTS,
		  DIRECT_SEGMENTS },
		{ 1, DS41F_DIRECT_RATIO, LARGEST_CONTEXT,
		  DS41F_INDEX_CANDIDATES_NONE, UINT32_MAX,
		  LARGEST_CONTEXT / DS41F_KEYS_PER_TILE /
			  DS41F_INDEX_SEGMENT_TILES },
		{ OFFSET_SPAN_ROWS, DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST,
		  DS41F_INDEX_CANDIDATES_READER, 1, READER_SEGMENTS },
	};
	context_text = "the most segments of a scan";
	for (size_t index = 0; index < COUNT_OF(cases); index++) {
		struct kernel_launch without[DS41F_INDEX_SCAN_LAUNCH_COUNT];
		struct kernel_launch with[DS41F_INDEX_SCAN_LAUNCH_COUNT];
		uint32_t without_count = 0, with_count = 0;
		uint64_t arena = 0;
		struct ds41f_index_scan_description description =
			valid_description_of_role(cases[index].rows,
						  cases[index].ratio,
						  cases[index].context,
						  cases[index].role, &arena);
		memset(without, UNTOUCHED_BYTE, sizeof(without));
		memset(with, UNTOUCHED_BYTE, sizeof(with));
		expect(ds41f_index_scan_prepare(&description, arena,
						&made_up_kernels, without,
						&without_count) == STATUS_OK,
		       "the scan at the context's own segments is prepared");
		description.most_segments = cases[index].most;
		expect(ds41f_index_scan_prepare(&description, arena,
						&made_up_kernels, with,
						&with_count) == STATUS_OK &&
			       with_count == without_count &&
			       with[DS41F_INDEX_SCAN_LAUNCH_SCAN].grid[1] ==
				       cases[index].expected,
		       "the scan's grid holds the most segments, or the context's where those are fewer");
		with[DS41F_INDEX_SCAN_LAUNCH_SCAN].grid[1] =
			without[DS41F_INDEX_SCAN_LAUNCH_SCAN].grid[1];
		expect(memcmp(with, without, sizeof(with)) == 0,
		       "nothing but the scan's grid changes");
	}
}

/* by_span: every launch as without it but for the kernels, and the scan's shared memory: of one session's 64 rows at
 * both ratios (the selection split at the deep contexts and whole at the short), of a share of the keys, of one row. */
static void test_by_span(void)
{
	static const struct {
		uint32_t rows, ratio, context, key_share;
		bool is_split;
	} cases[] = { { DS41F_SPAN_ROWS, DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST,
			0, true },
		      { DS41F_SPAN_ROWS, DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST,
			0, true },
		      { DS41F_SPAN_ROWS, DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST,
			DS41F_KEY_SHARES, true },
		      { DS41F_SPAN_ROWS, DS41F_POOLED_RATIO, SMALLEST_CONTEXT,
			0, false },
		      { 1, DS41F_POOLED_RATIO, DS41F_CONTEXT_MOST, 0, true } };
	context_text = "the span forms of a scan";
	for (size_t index = 0; index < COUNT_OF(cases); index++) {
		struct kernel_launch usual[DS41F_INDEX_SCAN_LAUNCH_COUNT];
		struct kernel_launch spans[DS41F_INDEX_SCAN_LAUNCH_COUNT];
		uint32_t usual_count = 0, span_count = 0;
		uint64_t arena = 0;
		struct ds41f_index_scan_description description =
			valid_description(cases[index].rows, cases[index].ratio,
					  cases[index].context, &arena);
		if (cases[index].key_share != 0) {
			const uint64_t held = held_entries(
				cases[index].context / cases[index].ratio,
				cases[index].key_share);
			description.key_share = cases[index].key_share;
			description.keys.byte_count =
				SESSIONS * held * DS41F_KEY_BYTES;
			description.scores.byte_count = cases[index].rows *
							held *
							DS41F_INDEX_SCORE_BYTES;
		}
		/* the split selection at any row count, as eight rows take it, its annex behind the scores */
		uint64_t end = arena;
		(void)next_range(&end, (uint64_t)cases[index].rows *
					       DS41F_INDEX_SPLIT_ROW_BYTES);
		description.split_rows = LINEAR_MAXIMUM_ROWS;
		description.selection =
			next_range(&end, (uint64_t)cases[index].rows *
						 DS41F_SELECTION_ROW_BYTES);
		arena = description.selection.byte_offset +
			description.selection.byte_count;
		memset(usual, UNTOUCHED_BYTE, sizeof(usual));
		memset(spans, UNTOUCHED_BYTE, sizeof(spans));
		expect(ds41f_index_scan_prepare(&description, arena,
						&made_up_kernels, usual,
						&usual_count) == STATUS_OK,
		       "the usual launches are prepared");
		description.by_span = 1;
		expect(ds41f_index_scan_prepare(&description, arena,
						&made_up_kernels, spans,
						&span_count) == STATUS_OK &&
			       span_count == usual_count &&
			       span_count ==
				       (cases[index].is_split ?
						1u + DS41F_INDEX_SPLIT_LAUNCH_COUNT :
						DS41F_INDEX_SCAN_LAUNCH_CANDIDATES),
		       "as many launches by the span forms");
		struct kernel_launch *const scan =
			&usual[DS41F_INDEX_SCAN_LAUNCH_SCAN];
		expect(scan->kernel == SCAN_HANDLE &&
			       scan->dynamic_shared_byte_count ==
				       DS41F_INDEX_QUERIES_ROW_BYTES,
		       "the usual scan's kernel and shared memory");
		scan->kernel = SPAN_SCAN_HANDLE;
		scan->dynamic_shared_byte_count = SPAN_SHARED_BYTES;
		for (uint32_t stage = 0; cases[index].is_split &&
					 stage < DS41F_INDEX_SPLIT_LAUNCH_COUNT;
		     stage++) {
			expect(usual[1u + stage].kernel ==
				       made_up_kernels.split[stage],
			       "the usual selection's kernels");
			usual[1u + stage].kernel =
				made_up_kernels.span_split[stage];
		}
		expect(memcmp(spans, usual, sizeof(spans)) == 0,
		       "nothing but the kernels and the scan's shared memory changes");
	}
}

/* A description that breaks a rule: refused with one error line holding the words, the launches untouched. */
static void expect_refused(const struct ds41f_index_scan_description *description,
			   uint64_t arena,
			   const struct ds41f_index_scan_kernels *kernels,
			   bool has_launches, const char *words,
			   const char *what)
{
	struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	struct kernel_launch untouched[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	char logged[CAPTURE_CAPACITY];
	memset(launches, UNTOUCHED_BYTE, sizeof(launches));
	memset(untouched, UNTOUCHED_BYTE, sizeof(untouched));
	capture_begin();
	uint32_t count = UNTOUCHED_BYTE;
	const result_status status =
		ds41f_index_scan_prepare(description, arena, kernels,
				   has_launches ? launches : NULL, &count);
	capture_end(logged, sizeof(logged));
	expect(status == STATUS_INVALID_ARGUMENT && count == UNTOUCHED_BYTE &&
		       memcmp(launches, untouched, sizeof(launches)) == 0,
	       what);
	expect_one_error_line_with(logged, words, what);
}

static void test_refused(void)
{
	static const uint32_t bad_rows[] = { 0, STEP_WIDE_MOST_ROWS + 1u };
	static const uint32_t bad_ratios[] = { 0, DS41F_POOLED_RATIO + 1u };
	static const uint32_t bad_contexts[] = {
		0, SMALLEST_CONTEXT + 1u, DS41F_CONTEXT_MOST + SMALLEST_CONTEXT
	};
	struct ds41f_index_scan_kernels without_scan = made_up_kernels;
	struct ds41f_index_scan_kernels without_select = made_up_kernels;
	struct ds41f_index_scan_kernels without_candidates = made_up_kernels;
	without_scan.scan = BACKEND_NO_KERNEL;
	without_select.select = BACKEND_NO_KERNEL;
	without_candidates.candidates = BACKEND_NO_KERNEL;
	uint64_t arena = 0;
	const struct ds41f_index_scan_description valid =
		valid_description(LINEAR_MAXIMUM_ROWS, DS41F_POOLED_RATIO,
				  LARGEST_CONTEXT, &arena);
	struct ds41f_index_scan_description broken = valid;
	struct linear_range *const ranges[] = {
		&broken.step,	 &broken.keys,	 &broken.queries,
		&broken.weights, &broken.scores, &broken.selection
	};
	context_text = "a refused description";
	expect_refused(NULL, arena, &made_up_kernels, true, RULE_MISSING,
		       "no description");
	expect_refused(&valid, arena, NULL, true, RULE_MISSING, "no kernels");
	expect_refused(&valid, arena, &made_up_kernels, false, RULE_MISSING,
		       "no launches to fill");
	expect_refused(&valid, arena, &without_scan, true, RULE_KERNEL,
		       "the scan's kernel is not prepared");
	expect_refused(&valid, arena, &without_select, true, RULE_KERNEL,
		       "the selection's kernel is not prepared");
	expect_refused(&valid, arena, &without_candidates, true, RULE_KERNEL,
		       "the candidates' kernel is not prepared");
	struct ds41f_index_scan_kernels without_records = made_up_kernels;
	without_records.scan_records = BACKEND_NO_KERNEL;
	broken.key_records = 1;
	expect_refused(&broken, arena, &without_records, true, RULE_KERNEL,
		       "the scan of the keys' records is not prepared");
	broken.key_records = KEY_FORMS;
	expect_refused(&broken, arena, &made_up_kernels, true,
		       "key_records 2: 0 or 1", "a key form of neither");
	broken = valid;
	broken.by_span = SPAN_FORMS;
	expect_refused(&broken, arena, &made_up_kernels, true,
		       "by_span 2: 0, or", "a span form of neither");
	broken.by_span = 1;
	broken.key_records = 1;
	expect_refused(&broken, arena, &made_up_kernels, true,
		       "by_span 1: 0, or",
		       "the span forms read no FP4 records");
	broken.key_records = 0;
	struct ds41f_index_scan_kernels without_spans = made_up_kernels;
	without_spans.span_scan = BACKEND_NO_KERNEL;
	expect_refused(&broken, arena, &without_spans, true, RULE_KERNEL,
		       "the span form of the scan is not prepared");
	for (size_t index = 0; index < COUNT_OF(bad_rows); index++) {
		broken = valid;
		broken.row_count = bad_rows[index];
		expect_refused(&broken, arena, &made_up_kernels, true,
			       RULE_COUNTS, "a row count out of range");
		broken = valid;
		broken.ratio = bad_ratios[index];
		expect_refused(&broken, arena, &made_up_kernels, true,
			       RULE_COUNTS, "a ratio of neither 1 nor 2");
	}
    for (size_t index = 0; index < COUNT_OF(bad_contexts); index++) {
        broken = valid;
        broken.context_token_limit = bad_contexts[index];
        expect_refused(&broken, arena, &made_up_kernels, true, RULE_COUNTS, "a context of none, part granules or more");
    }
    broken = valid;
    broken.session_capacity = 0;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_COUNTS, "no session");
    broken = valid;
    broken.session_capacity = SESSIONS + 1u;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_TOUCHED, "a session more than the key tiles hold");
    for (size_t range = 0; range < COUNT_OF(ranges); range++) {
        broken = valid;
        ranges[range]->byte_offset += 1u;
        expect_refused(&broken, arena, &made_up_kernels, true, RULE_ALIGNED, "a range off the alignment");
        broken = valid;
        ranges[range]->byte_count -= 1u;
        expect_refused(&broken, arena, &made_up_kernels, true, RULE_TOUCHED, "a range a byte short");
        broken = valid;
        ranges[range]->byte_offset = arena - ranges[range]->byte_count + ALIGNMENT;
        expect_refused(&broken, arena, &made_up_kernels, true, RULE_ARENA, "a range that leaves the arena");
    }
    broken = valid;
    broken.selection.byte_offset = broken.scores.byte_offset;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_SHARED, "the selection on the scores");
    expect_refused(&valid, arena - 1u, &made_up_kernels, true, RULE_ARENA, "an arena a byte short of the last range");
    broken = valid;
    broken.candidate_role = DS41F_INDEX_CANDIDATES_READER + 1u;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_COUNTS, "a candidate role not known");
    broken = valid;
    broken.key_share = DS41F_KEY_SHARES + 1u;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_COUNTS,
		   "a share of the keys beyond the last");
    uint64_t role_arena = 0;
    const struct ds41f_index_scan_description reader = valid_description_of_role(
	    LINEAR_MAXIMUM_ROWS, DS41F_DIRECT_RATIO, LARGEST_CONTEXT,
	    DS41F_INDEX_CANDIDATES_READER, &role_arena);
    broken = reader;
    broken.ratio = DS41F_POOLED_RATIO;
    expect_refused(&broken, role_arena, &made_up_kernels, true, RULE_COUNTS, "a candidate role at ratio 2");
    broken = reader;
    broken.key_share = 1u;
    expect_refused(&broken, role_arena, &made_up_kernels, true, RULE_COUNTS,
		   "a candidate role over a share of the keys");
    broken = reader;
    broken.candidates.byte_offset += 1u;
    expect_refused(&broken, role_arena, &made_up_kernels, true, RULE_ALIGNED, "the candidates off the alignment");
    broken = reader;
    broken.candidates.byte_count -= 1u;
    expect_refused(&broken, role_arena, &made_up_kernels, true, RULE_TOUCHED, "the candidates a byte short");
    broken = reader;
    broken.candidates.byte_offset = broken.selection.byte_offset;
    expect_refused(&broken, role_arena, &made_up_kernels, true, RULE_SHARED, "the candidates on the selection");
    struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
    capture_begin();
    const result_status uncounted =
	    ds41f_index_scan_prepare(&valid, arena, &made_up_kernels, launches, NULL);
    char logged[CAPTURE_CAPACITY];
    capture_end(logged, sizeof(logged));
    expect(uncounted == STATUS_INVALID_ARGUMENT,
	   "no place for the count of the launches");
}

static void test_split_refused(void)
{
    uint64_t arena = 0;
    const struct ds41f_index_scan_description valid = valid_description_of_role(
	    DS41F_INDEX_SPLIT_MAX_ROWS, DS41F_DIRECT_RATIO, DS41F_CONTEXT_MOST,
	    DS41F_INDEX_CANDIDATES_SOURCE, &arena);
    struct ds41f_index_scan_description broken = valid;
    struct ds41f_index_scan_kernels kernels = made_up_kernels;
    context_text = "split preparation and its scratch annex";
    for (uint32_t pass = 0; pass < DS41F_INDEX_SPLIT_LAUNCH_COUNT; pass++) {
	    kernels = made_up_kernels;
	    kernels.split[pass] = BACKEND_NO_KERNEL;
	    expect_refused(&valid, arena, &kernels, true, RULE_KERNEL,
			   "each split pass needs a prepared kernel");
    }
    broken.by_span = 1;
    expect_refused(&broken, arena, &made_up_kernels, true, "by_span 1: 0, or",
		   "a candidate source has no span form");
    uint64_t span_arena = 0;
    struct ds41f_index_scan_description spans =
	    valid_description(DS41F_INDEX_SPLIT_MAX_ROWS, DS41F_POOLED_RATIO,
			      DS41F_CONTEXT_MOST, &span_arena);
    spans.by_span = 1;
    for (uint32_t pass = 0; pass < DS41F_INDEX_SPLIT_LAUNCH_COUNT; pass++) {
	    kernels = made_up_kernels;
	    kernels.span_split[pass] = BACKEND_NO_KERNEL;
	    expect_refused(
		    &spans, span_arena, &kernels, true, RULE_KERNEL,
		    "each split pass by the span forms needs a prepared kernel");
    }
    broken = valid;
    kernels = made_up_kernels;
    broken.scores.byte_count -= 1u;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_TOUCHED,
                   "scratch bytes cannot hide a short score payload");
    broken = valid;
    broken.selection.byte_offset = valid.scores.byte_offset + valid.scores.byte_count;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_SHARED,
                   "the scratch annex may not overwrite selected positions");
    broken = valid;
    broken.candidates.byte_offset = valid.scores.byte_offset + valid.scores.byte_count;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_SHARED,
                   "the scratch annex may not overwrite candidate blocks");
    broken = valid;
    broken.scores.byte_offset = arena;
    const uint64_t scratch_bytes =
	    (uint64_t)valid.row_count * DS41F_INDEX_SPLIT_ROW_BYTES;
    const uint64_t score_end = arena + valid.scores.byte_count;
    expect_refused(&broken, score_end, &made_up_kernels, true, RULE_ARENA,
                   "score payload fits but the scratch annex is absent");
    expect_refused(&broken, score_end + scratch_bytes - 1u, &made_up_kernels, true, RULE_ARENA,
                   "the scratch annex is a byte short");
    expect_accepted(&broken, score_end + scratch_bytes);
    broken.scores.byte_offset = UINT64_MAX - valid.scores.byte_count - (ALIGNMENT - 1u);
    expect_refused(&broken, UINT64_MAX, &made_up_kernels, true, RULE_ARENA,
                   "a score payload near UINT64_MAX leaves no space for scratch");
    broken = valid;
    broken.scores.byte_count += 1u;
    expect_refused(&broken, arena, &made_up_kernels, true, RULE_ALIGNED,
                   "the scratch annex must begin on an aligned offset");
    broken = valid;
    broken.scores.byte_count += ALIGNMENT;
    broken.selection.byte_offset += ALIGNMENT;
    broken.candidates.byte_offset += ALIGNMENT;
    expect_accepted(&broken, arena + ALIGNMENT);

    for (uint32_t pass = 0; pass < DS41F_INDEX_SPLIT_LAUNCH_COUNT; pass++) {
	    kernels.split[pass] = BACKEND_NO_KERNEL;
    }
    static const struct {
        uint32_t rows, context;
    } fallbacks[] = { { 1, LARGEST_CONTEXT },
		      { DS41F_INDEX_SPLIT_MAX_ROWS + 1u,
			DS41F_INDEX_SPLIT_DEEP_MIN_ENTRIES - DS41F_CONTEXT_GRANULE },
		      { DS41F_INDEX_SPLIT_DEEP_MAX_ROWS + 1u, DS41F_CONTEXT_MOST },
		      { WIDE_LEGACY_ROWS, DS41F_CONTEXT_MOST },
		      { STEP_WIDE_MOST_ROWS, DS41F_CONTEXT_MOST } };
    for (size_t index = 0; index < COUNT_OF(fallbacks); index++) {
        uint64_t fallback_arena = 0;
	const struct ds41f_index_scan_description fallback =
		valid_description(fallbacks[index].rows, DS41F_DIRECT_RATIO,
				  fallbacks[index].context, &fallback_arena);
	struct kernel_launch launches[DS41F_INDEX_SCAN_LAUNCH_COUNT];
	uint32_t count = 0;
	expect(ds41f_index_scan_prepare(&fallback, fallback_arena, &kernels, launches,
				  &count) == STATUS_OK &&
		       count == DS41F_INDEX_SCAN_LAUNCH_CANDIDATES &&
		       launches[DS41F_INDEX_SCAN_LAUNCH_SELECT].kernel ==
			       SELECT_HANDLE,
	       "small and wide fallback needs no scratch or split handles");
    }
}

/* ---- the key shares ---- */

static void test_share_places(void)
{
	uint32_t own[SHARES] = { 0 };
	context_text = "the entries of the cards";
	for (uint32_t entry = 0; entry <= SHARE_COUNTED_ENTRIES; entry++) {
		uint32_t sum = 0;
		for (uint32_t share = 0; share < SHARES; share++) {
			sum += ds41f_key_share_entries(entry, share);
			expect(ds41f_key_share_entries(entry, share) ==
					       own[share] &&
				       own[share] <= ds41f_key_entries_held(
							     entry, share + 1u),
			       "a card has the entries of its tiles, and room for them");
		}
		expect(sum == entry &&
			       ds41f_key_entries_held(entry, 0) == entry,
		       "every entry is one card's; without shares a card holds all");
		const uint32_t share = entry / DS41F_KEYS_PER_TILE % SHARES;
		expect(ds41f_key_share_place(entry) == own[share] &&
			       ds41f_key_share_entry(own[share], share) ==
				       entry,
		       "an entry's place is the count of its card's before it, and back");
		own[share]++;
	}
	const uint32_t most = DS41F_CONTEXT_MOST / DS41F_POOLED_RATIO;
	expect(ds41f_key_share_entry(ds41f_key_share_place(most - 1u),
				     SHARES - 1u) == most - 1u &&
		       ds41f_key_entries_held(most, 1u) == most / SHARES,
	       "the longest context's last entry is the last card's");
}

/* A pool's scores of an entry each, a card's of its own, and of the entries that some card picked */
struct share_scores {
	uint16_t *whole, *own, *best;
	uint32_t *entries;
	bool *is_picked;
};

/* `count` entries' scores: the whole pool's selection, and that of the cards' own 512 best together. */
static bool share_selection_is_whole(const struct share_scores *scores,
				     uint32_t count)
{
	int32_t whole[SELECTED], merged[SELECTED], places[SELECTED];
	uint32_t picked = 0;
	const uint32_t parts = ds41f_index_ring_parts(count);
	const uint32_t packs = ds41f_index_ring_packs(count);
	for (uint32_t entry = 0; entry < count; entry++)
		scores->whole[entry] = (uint16_t)(SHARE_SCORE_FIRST +
						  (entry * SHARE_HASH_FACTOR >>
						   SHARE_HASH_SHIFT) %
							  SHARE_SCORES);
	ds41f_test_index_select(scores->whole, count, false, whole);
	if (parts == 0) {
		for (uint32_t pick = 0; pick < SELECTED; pick++)
			merged[pick] = pick < count ? (int32_t)pick :
						      DS41F_INDEX_NO_POSITION;
		return packs == 0 && count <= SELECTED &&
		       memcmp(whole, merged, sizeof(whole)) == 0;
	}
	if (parts == 1u) {
		struct ds41f_index_picks packed[SHARES] = { 0 };
		if (count <= SELECTED || count > SHARES * SELECTED ||
		    packs * DS41F_KEYS_PER_TILE <
			    ds41f_key_share_entries(count, 0) ||
		    (packs - 1u) * DS41F_KEYS_PER_TILE >=
			    ds41f_key_share_entries(count, 0))
			return false;
		for (uint32_t entry = 0; entry < count; entry++) {
			const uint32_t share =
				entry / DS41F_KEYS_PER_TILE % SHARES;
			const uint32_t place = ds41f_key_share_place(entry);
			packed[share].picks[place / SCORES_PER_WORD] |=
				(uint32_t)scores->whole[entry]
				<< (place % SCORES_PER_WORD *
				    DS41F_INDEX_PICK_SCORE_SHIFT);
		}
		for (uint32_t share = 0; share < SHARES; share++) {
			for (uint32_t place = 0;
			     place < ds41f_key_share_entries(count, share);
			     place++) {
				const uint32_t word =
					packed[share]
						.picks[place / SCORES_PER_WORD];
				scores->own[ds41f_key_share_entry(place, share)] =
					(uint16_t)(word >>
						   (place % SCORES_PER_WORD *
						    DS41F_INDEX_PICK_SCORE_SHIFT));
			}
		}
		ds41f_test_index_select(scores->own, count, false, merged);
		return memcmp(whole, merged, sizeof(whole)) == 0;
	}
	for (uint32_t share = 0; share < SHARES; share++) {
		const uint32_t held = ds41f_key_share_entries(count, share);
		if (parts != DS41F_INDEX_RING_PARTS || held < SELECTED ||
		    (size_t)packs * EXACT_RING_PACK_BYTES !=
			    SELECTED * sizeof(uint32_t) +
				    (ds41f_key_share_entries(
					     count,
					     0) > DS41F_INDEX_PICK_PLACE_MASK +
							     1u ?
					     EXACT_RING_PACK_BYTES :
					     0u))
			return false;
		for (uint32_t place = 0; place < held; place++)
			scores->own[place] =
				scores->whole[ds41f_key_share_entry(place,
								    share)];
		ds41f_test_index_select(scores->own, held, false, places);
		uint32_t start = 0, end = SELECTED;
		while (start < end) {
			const uint32_t mid = (start + end) >> 1u;
			if ((uint32_t)places[mid] <=
			    DS41F_INDEX_PICK_PLACE_MASK)
				start = mid + 1u;
			else
				end = mid;
		}
		for (uint32_t pick = 0; pick < SELECTED; pick++) {
			const uint32_t place = (uint32_t)places[pick];
			const uint32_t restored =
				(place & DS41F_INDEX_PICK_PLACE_MASK) +
				(pick < start ?
					 0u :
					 DS41F_INDEX_PICK_PLACE_MASK + 1u);
			if (restored != place || place >= held)
				return false;
			scores->is_picked[ds41f_key_share_entry(restored,
								share)] = true;
		}
	}
	for (uint32_t entry = 0; entry < count; entry++)
		if (scores->is_picked[entry]) {
			scores->entries[picked] = entry;
			scores->best[picked++] = scores->whole[entry];
		}
	ds41f_test_index_select(scores->best, picked, false, merged);
	for (uint32_t pick = 0; pick < SELECTED && merged[pick] >= 0; pick++)
		merged[pick] = (int32_t)scores->entries[merged[pick]];
	return memcmp(whole, merged, sizeof(whole)) == 0;
}

static void share_selection_held(uint32_t count)
{
	const struct share_scores scores = {
		calloc(count + 1u, sizeof(*scores.whole)),
		calloc(count + 1u, sizeof(*scores.own)),
		calloc(count + 1u, sizeof(*scores.best)),
		calloc(count + 1u, sizeof(*scores.entries)),
		calloc(count + 1u, sizeof(*scores.is_picked))
	};
	expect(scores.whole != NULL && scores.own != NULL &&
		       scores.best != NULL && scores.entries != NULL &&
		       scores.is_picked != NULL &&
		       share_selection_is_whole(&scores, count),
	       "the best of the cards' best are the whole pool's");
	free(scores.whole);
	free(scores.own);
	free(scores.best);
	free(scores.entries);
	free(scores.is_picked);
}

/* A valid description of a card's share, ranges one behind another; its scores last. */
static struct ds41f_index_share_description
share_description(uint64_t *arena_out)
{
	const uint64_t held =
		held_entries(LARGEST_CONTEXT / DS41F_POOLED_RATIO, SHARES - 1u);
	uint64_t end = 0;
	struct ds41f_index_share_description own = {
		.share_stride = (uint64_t)STEP_WIDE_LEAST_ROWS *
				DS41F_ARRAY_ALIGNMENT_BYTES *
				LINEAR_MAXIMUM_ROWS,
		.context_token_limit = LARGEST_CONTEXT,
		.ratio = DS41F_POOLED_RATIO,
		.key_share = SHARES - 1u,
		.row_count = SHARE_ROWS,
		.step_row_first = SHARE_FIRST_ROW
	};
	own.step = next_range(&end,
			      STEP_BLOCK_BYTES_VALUE +
				      (uint64_t)(SHARE_FIRST_ROW + SHARE_ROWS) *
					      STEP_ROW_BYTES_VALUE);
	own.selection = next_range(&end, (uint64_t)SHARE_ROWS *
						 DS41F_SELECTION_ROW_BYTES);
	own.picks =
		next_range(&end, (SHARES - 1u) * own.share_stride +
					 (uint64_t)SHARE_ROWS *
						 DS41F_INDEX_PICKS_ROW_BYTES);
	own.scores =
		next_range(&end, SHARE_ROWS * held * DS41F_INDEX_SCORE_BYTES);
	*arena_out = own.scores.byte_offset + own.scores.byte_count;
	return own;
}

static void test_share_launches(void)
{
	uint64_t arena = 0;
	const struct ds41f_index_share_description own =
		share_description(&arena);
	const struct ds41f_index_picks_arguments picks = {
		own.step.byte_offset,
		own.scores.byte_offset,
		own.selection.byte_offset,
		own.picks.byte_offset + (own.key_share - 1u) * own.share_stride,
		own.context_token_limit,
		own.ratio,
		own.key_share,
		own.step_row_first
	};
	const struct ds41f_index_merge_arguments merge = {
		own.step.byte_offset,	 own.picks.byte_offset,
		own.share_stride,	 own.selection.byte_offset,
		own.context_token_limit, own.ratio,
		own.step_row_first,	 0
	};
	const void *const records[] = { &picks, &merge };
	const uint32_t handles[] = { PICKS_HANDLE, MERGE_HANDLE };
	struct kernel_launch made[COUNT_OF(records)];
	context_text = "the launches of a card's share";
	expect(ds41f_index_picks_prepare(&own, arena, &made_up_kernels,
					 &made[0]) == STATUS_OK &&
		       ds41f_index_merge_prepare(&own, own.scores.byte_offset,
						 &made_up_kernels,
						 &made[1]) == STATUS_OK,
	       "both are prepared, the merge without the scores");
	for (size_t launch = 0; launch < COUNT_OF(records); launch++) {
		struct kernel_launch expected;
		memset(&expected, 0, sizeof(expected));
		expected.kernel = handles[launch];
		expected.grid[0] = SHARE_ROWS;
		expected.block[0] = DS41F_INDEX_SHARE_THREADS;
		for (uint32_t axis = 1; axis < LAUNCH_DIMENSIONS; axis++)
			expected.grid[axis] = expected.block[axis] = 1;
		expected.argument_byte_count = sizeof(picks);
		memcpy(expected.argument, records[launch], sizeof(picks));
		expect(memcmp(&made[launch], &expected, sizeof(expected)) == 0,
		       "a launch is its record's, every byte");
	}
}

/* A broken description: refused by both, or by the picks alone, with a line of the words. */
static void share_refused(const struct ds41f_index_share_description *own,
			  uint64_t arena,
			  const struct ds41f_index_scan_kernels *kernels,
			  bool merge_too, const char *words, const char *what)
{
	struct kernel_launch launch;
	char logged[CAPTURE_CAPACITY];
	capture_begin();
	const result_status status =
		ds41f_index_picks_prepare(own, arena, kernels, &launch);
	capture_end(logged, sizeof(logged));
	expect(status == STATUS_INVALID_ARGUMENT, what);
	expect_one_error_line_with(logged, words, what);
	capture_begin();
	const result_status merged =
		ds41f_index_merge_prepare(own, arena, kernels, &launch);
	capture_end(logged, sizeof(logged));
	expect(merged == (merge_too ? STATUS_INVALID_ARGUMENT : STATUS_OK),
	       what);
}

static void test_share_refused(void)
{
	uint64_t arena = 0;
	const struct ds41f_index_share_description valid =
		share_description(&arena);
	struct ds41f_index_share_description own = valid;
	struct ds41f_index_scan_kernels kernels = made_up_kernels;
	context_text = "a refused share";
	kernels.picks = BACKEND_NO_KERNEL;
	share_refused(&valid, arena, &kernels, false, RULE_KERNEL,
		      "the picks' kernel is not prepared");
	own.ratio = DS41F_DIRECT_RATIO;
	own.context_token_limit =
		DS41F_CONTEXT_MOST / DS41F_POOLED_RATIO + DS41F_CONTEXT_GRANULE;
	own.scores.byte_count =
		(uint64_t)SHARE_ROWS * DS41F_INDEX_SCORE_BYTES *
		ds41f_key_entries_held(own.context_token_limit, own.key_share);
	share_refused(&own, own.scores.byte_offset + own.scores.byte_count,
		      &made_up_kernels, true, RULE_SHARES,
		      "the first tile beyond the high bit of a pick");
	own = valid;
	own.key_share = 0;
	share_refused(&own, arena, &made_up_kernels, true, RULE_SHARES,
		      "no share");
	own.key_share = SHARES + 1u;
	share_refused(&own, arena, &made_up_kernels, true, RULE_SHARES,
		      "a share beyond the last");
	own = valid;
	own.row_count = 0;
	share_refused(&own, arena, &made_up_kernels, true, RULE_SHARES,
		      "no row");
	own = valid;
	own.share_stride += LINEAR_OFFSET_ALIGNMENT_BYTES >> 1u;
	share_refused(&own, arena, &made_up_kernels, true, RULE_SHARES,
		      "a stride off the arrays' alignment");
	own = valid;
	own.share_stride = 0;
	share_refused(&own, arena, &made_up_kernels, true, RULE_SHARES,
		      "a stride that does not hold the rows");
	own = valid;
	own.picks.byte_count -= 1u;
	share_refused(&own, arena, &made_up_kernels, true, RULE_TOUCHED,
		      "the picks a byte short");
	own = valid;
	own.scores.byte_count -= 1u;
	share_refused(&own, arena, &made_up_kernels, false, RULE_TOUCHED,
		      "the scores a byte short, which the merge does not read");
	own = valid;
	own.picks.byte_offset = own.selection.byte_offset;
	share_refused(&own, arena, &made_up_kernels, true, RULE_SHARED,
		      "the picks on the selection");
}

static void test_key_shares(void)
{
	static const uint32_t counts[] = {
		0,
		1,
		DS41F_KEYS_PER_TILE,
		DS41F_KEY_SHARE_TURN_ENTRIES + 1u,
		SELECTED - 1u,
		SELECTED,
		SELECTED + 1u,
		SHARES * SELECTED - 1u,
		SHARES * SELECTED,
		SHARES * SELECTED + 1u,
		SHARES * SELECTED + DS41F_KEYS_PER_TILE,
		DS41F_INDEX_LOW_ENTRIES,
		DS41F_INDEX_LOW_ENTRIES + 1u,
		LARGEST_CONTEXT,
		DS41F_CONTEXT_MOST / DS41F_POOLED_RATIO
	};
	test_share_places();
	context_text = "the selection from the cards' picks";
	for (size_t index = 0; index < COUNT_OF(counts); index++)
		share_selection_held(counts[index]);
	test_share_launches();
	test_share_refused();
}

/* ---- the reference ---- */

static void test_rounding(void)
{
    uint32_t back = 0, ordered = 0, compared = 0;
    context_text = "the host's FP16";
    for (uint32_t bits = 0; bits < HALF_PATTERNS; bits++) {
        const double value = ds41f_test_index_half_value((uint16_t)bits);
        back += ds41f_test_index_half_nearest(value) == (isnan(value) ? HALF_NOT_A_NUMBER : bits) ? 1u : 0u;
    }
    expect(back == HALF_PATTERNS, "every FP16 pattern comes back from its value (a not-a-number as the quiet one)");
    expect(ds41f_test_index_half_nearest(1.0 + ldexp(1.0, HALF_PLACE_AT_ONE - 1)) == HALF_ONE &&
               ds41f_test_index_half_nearest(1.0 + ldexp(THREE_HALF_PLACES, HALF_PLACE_AT_ONE - 1)) ==
                   HALF_ONE_AND_TWO_PLACES &&
               ds41f_test_index_half_nearest(BELOW_OVERFLOW) == HALF_LARGEST &&
               ds41f_test_index_half_nearest(OVERFLOW_AT) == HALF_INFINITY &&
               ds41f_test_index_half_nearest(-OVERFLOW_AT) == (HALF_INFINITY | HALF_SIGN) &&
               ds41f_test_index_half_nearest(ldexp(1.0, HALF_SUBNORMAL_PLACE - 1)) == 0 &&
               ds41f_test_index_half_nearest(ldexp(THREE_HALF_PLACES, HALF_SUBNORMAL_PLACE - 1)) == HALF_TWO_SMALLEST &&
               ds41f_test_index_half_nearest(-0.0) == HALF_SIGN,
           "ties to even, the largest numbers, subnormals and the sign of zero, by hand");
    for (uint32_t first = 0; first < HALF_PATTERNS; first += ORDER_STRIDE_FIRST) {
        for (uint32_t second = 0; second < HALF_PATTERNS; second += ORDER_STRIDE_SECOND) {
            const double a = ds41f_test_index_half_value((uint16_t)first), b =
                ds41f_test_index_half_value((uint16_t)second);
            if (!isnan(a) && !isnan(b) && (a != b || first == second)) {
                compared++;
                ordered += (a < b) ==
                    (ds41f_test_index_order_key((uint16_t)first) < ds41f_test_index_order_key((uint16_t)second))
                               ? 1u : 0u;
            }
        }
    }
    expect(compared != 0 && ordered == compared &&
           ds41f_test_index_order_key(HALF_SIGN) < ds41f_test_index_order_key(0),
           "order keys follow the values, -0 below +0");
}

/* The FP16 value placed at a byte of a lane order is the natural one of (vector, dim): vector 128 + dim. */
static bool is_placed_by_hand(const unsigned char *placed, const struct placed_by_hand *cases, size_t case_count)
{
    bool is_hand = true;
    for (size_t index = 0; index < case_count; index++) {
        uint16_t value = 0;
        memcpy(&value, placed + cases[index].byte_offset, sizeof(value));
        is_hand = is_hand && (uint32_t)value == cases[index].vector * DIMS + cases[index].dim;
    }
    return is_hand;
}

static void test_layouts_and_hand_cases(void)
{
    static uint16_t query[HEADS * DIMS];
    static unsigned char placed[DS41F_INDEX_QUERIES_ROW_BYTES];
    static unsigned char tile[DS41F_TILE_BYTES];
    static uint16_t scores[HAND_KEYS];
    static uint32_t seen[HEADS * DIMS];
    uint16_t key[DIMS] = {0};
    uint16_t weights[HEADS] = {0};
    int32_t selected[SELECTED];
    double sums[DS41F_TEST_INDEX_SUM_HEADS_IN_ORDER + 1u];
    bool is_hand = true;
    context_text = "the host's layouts, a score and selections by hand";
    for (uint32_t value = 0; value < HEADS * DIMS; value++) {
        query[value] = (uint16_t)value;
    }
    ds41f_test_index_place_queries(query, placed);
    for (uint32_t key_place = 0; key_place < DS41F_KEYS_PER_TILE; key_place++) {
	    ds41f_test_index_place_key(&query[(size_t)key_place * DIMS], tile,
				 key_place);
    }
    for (size_t half = 0; half < sizeof(placed) / sizeof(uint16_t); half++) {
        uint16_t value = 0;
        memcpy(&value, placed + half * sizeof(uint16_t), sizeof(value));
        seen[value]++;
        if (half < sizeof(tile) / sizeof(uint16_t)) {
            memcpy(&value, tile + half * sizeof(uint16_t), sizeof(value));
            seen[value]++;
        }
    }
    for (uint32_t value = 0; value < HEADS * DIMS; value++) {
	    is_hand =
		    is_hand &&
		    seen[value] ==
			    (value < DS41F_KEYS_PER_TILE * DIMS ? 1u + 1u : 1u);
    }
    expect(is_hand, "the lane orders place every value once");
    expect(is_placed_by_hand(placed, queries_by_hand, COUNT_OF(queries_by_hand)) &&
               is_placed_by_hand(tile, keys_by_hand, COUNT_OF(keys_by_hand)),
           "values lie at the bytes ds41f_geometry.h's formulas give them");
    memset(query, 0, sizeof(query));
    key[0] = ds41f_test_index_half_nearest(HAND_KEY_VALUE);
    query[(size_t)HAND_PLAIN * DIMS] = HALF_ONE;
    query[(size_t)HAND_DOUBLED * DIMS] = ds41f_test_index_half_nearest(HAND_DOUBLE);
    query[(size_t)HAND_HALVED * DIMS] = HALF_ONE;
    query[(size_t)HAND_BELOW_ZERO * DIMS] = HALF_ONE | HALF_SIGN;
    weights[HAND_PLAIN] = BFLOAT16_TWO;
    weights[HAND_DOUBLED] = BFLOAT16_TWO;
    weights[HAND_HALVED] = BFLOAT16_HALF;
    weights[HAND_BELOW_ZERO] = BFLOAT16_MINUS_ONE;
    for (uint32_t sum = DS41F_TEST_INDEX_SUM_DOUBLE; sum <= DS41F_TEST_INDEX_SUM_HEADS_IN_ORDER; sum++) {
        ds41f_test_index_scores(query, weights, key, 1, (enum ds41f_test_index_sum)sum, &sums[sum]);
    }
    expect(sums[DS41F_TEST_INDEX_SUM_DOUBLE] == HAND_SCORE && sums[DS41F_TEST_INDEX_SUM_TREE] == HAND_SCORE &&
               sums[DS41F_TEST_INDEX_SUM_HEADS_IN_ORDER] == HAND_SCORE,
           "a score worked out by hand, the same in every sum");
    memset(query, 0, sizeof(query));
    memset(weights, 0, sizeof(weights));
    key[0] = HALF_ONE;
    for (uint32_t head = 0; head < HEADS; head++) {
        query[(size_t)head * DIMS] = HALF_ONE;
    }
    weights[TREE_LARGE] = BFLOAT16_TWO_TO_24;
    weights[TREE_LARGE_NEGATIVE] = BFLOAT16_MINUS_TWO_TO_24;
    weights[TREE_ONE] = BFLOAT16_ONE;
    for (uint32_t sum = DS41F_TEST_INDEX_SUM_DOUBLE; sum <= DS41F_TEST_INDEX_SUM_HEADS_IN_ORDER; sum++) {
        ds41f_test_index_scores(query, weights, key, 1, (enum ds41f_test_index_sum)sum, &sums[sum]);
    }
    expect(sums[DS41F_TEST_INDEX_SUM_DOUBLE] == 1.0 && sums[DS41F_TEST_INDEX_SUM_HEADS_IN_ORDER] == 1.0 &&
               sums[DS41F_TEST_INDEX_SUM_TREE] == 0.0 && !signbit(sums[DS41F_TEST_INDEX_SUM_TREE]),
           "the tree: (2^24 + 1) in v_0 loses the 1 in float32, then -2^24 leaves +0; double and in order keep 1");
    /* one score everywhere: the lowest 512 positions; with the break the highest */
    memset(scores, 0, sizeof(scores));
    ds41f_test_index_select(scores, HAND_KEYS, false, selected);
    expect(selected[0] == 0 && selected[SELECTED - 1u] == (int32_t)(SELECTED - 1u), "all tied: the lowest 512");
    ds41f_test_index_select(scores, HAND_KEYS, true, selected);
    expect(selected[0] == (int32_t)(HAND_KEYS - SELECTED) && selected[SELECTED - 1u] == (int32_t)(HAND_KEYS - 1u),
           "all tied, the break: the highest 512");
    /* rising scores (subnormal patterns) to HAND_TIES_FROM, then the largest number: those and the highest rising */
    for (uint32_t position = 0; position < HAND_KEYS; position++) {
        scores[position] = (uint16_t)(position < HAND_TIES_FROM ? position : HALF_LARGEST);
    }
    ds41f_test_index_select(scores, HAND_KEYS, false, selected);
    is_hand = true;
    for (uint32_t output = 0; output < SELECTED; output++) {
        is_hand = is_hand && selected[output] == (int32_t)(HAND_KEYS - SELECTED + output);
    }
    expect(is_hand, "rising, then tied above them: positions 88 to 599");
    ds41f_test_index_select(scores, HAND_TIES_FROM, false, selected);
    expect(selected[0] == 0 &&
		   selected[HAND_TIES_FROM - 1u] ==
			   (int32_t)(HAND_TIES_FROM - 1u) &&
		   selected[HAND_TIES_FROM] == DS41F_INDEX_NO_POSITION &&
		   selected[SELECTED - 1u] == DS41F_INDEX_NO_POSITION,
	   "512 entries or fewer: every one, then -1");
}

int main(void)
{
    capture_descriptor = mkstemp(capture_path);
    error_stream_descriptor = dup(STDERR_FILENO);
    if (capture_descriptor < 0 || error_stream_descriptor < 0 || unlink(capture_path) != 0) {
        (void)printf("FAILED: the temporary file that stands in for the error stream\n");
        return EXIT_FAILURE;
    }
    test_kernels_prepare();
    test_span_kernels_prepare();
    test_accepted();
    test_most_segments();
    test_by_span();
    test_span_rows();
    test_offset_rows();
    test_refused();
    test_split_refused();
    test_key_shares();
    test_rounding();
    test_layouts_and_hand_cases();
    (void)close(capture_descriptor);
    (void)close(error_stream_descriptor);
    if (failures != 0) {
        (void)printf("index_scan_test: %d failures\n", failures);
        return EXIT_FAILURE;
    }
    (void)printf("index_scan_test passed\n");
    return EXIT_SUCCESS;
}
