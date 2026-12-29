/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * ds41f_attention_core_test: ds41f_attention_core.c against ds41f_attention_core.h and ds41f_attention_core_records.h,
 * and the host reference of the core (attention_core_reference.h) on rows whose results are known exactly. No card: a
 * prepare function is arithmetic on a description, the arena a number, the kernel handle a made-up number, and the
 * kernel is prepared on the registry of the host memory backend.
 *
 *   - The reference: its exponential at known points; its FP16 rounding at every boundary, and back to the bits of
 *     each of the 63,488 finite FP16 numbers; rows of exact results in the three forms: one key (the output is the
 *     key, rounded to bfloat16 in the kernels' forms), two keys of one score (their mean), a sink of the key's score
 *     (half the key), the rotation by a quarter turn (the pair swapped, one negated); one stored word of a key
 *     changed changes the output; a row whose maximum rises by more than the step: every form within the tolerance;
 *     two keys whose p FP16 and bfloat16 round apart: each kernel's form its own weight, by hand; the turning back
 *     of pairs whose bfloat16 bits tell its contraction from the other two forms: the record header's, written out
 *     here.
 *   - The launch of the model's layout (8 rows, 3 sessions, 16,384 tokens, pool ratio 2, so theta 1): its kernel in
 *     each order, grid, block, shared memory and every member of its record against figures computed by hand, every
 *     byte behind the record zero; heads 24 .. 39 alone; the window alone (theta 0), whose pool and selection are
 *     neither read nor checked.
 *   - The softmax once a row (softmax_once): its three launches of 64 and of 16 heads by hand; the launches without it
 *     wherever it does not apply; 2 refused.
 *   - The row form (row_blocks): its three launches by hand, the softmax's as without it, and its two with the softmax
 *     joined; the launches without it wherever it does not apply; 3 refused.
 *   - A rank's step (ds41f_attention_core_step_prepare): its two launches by hand at 4 and 5 rows; everywhere else the
 *     launches of ds41f_attention_core_prepare; its refusals those of the reference order's scores.
 *   - The ranges laid out tight are accepted; one byte less in any of them, or in the arena, is refused.
 *   - Every refusal of ds41f_attention_core.h, each alone in a description otherwise accepted: the status, one error
 *     line with the words of its rule, the launch untouched.
 *   - The kernels' preparation: its refusals, a card of no build (its status back, one error line), a card whose
 *     table takes the first kernel and not the second (the second named, both handles untouched), and on a card of
 *     each class its functions asked by their file, their names and the size of their record (the softmax once a
 *     row's two on class 80 alone); the draft's block core left unprepared.
 *   - The block core (dspark_v1/DESIGN.md C3, H3): window_mode BLOCK at 1 to 8 rows, the fixed order's launch of its
 *     own kernel, no pool, rotation use 0; refused: with a pool of either ratio, in the reference order, a window
 *     mode beyond BLOCK, its kernel unprepared.
 * A failure is one line on the standard output: the case, and what was expected of it.
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "models/deepseek_v41_flash/attention/ds41f_attention_core.h"
#include "support/log_expectation.h"
#include "engine/backend/backend_seam.h"
#include "ds41f_attention_core_reference.h"
#include "support/host_memory_backend.h"
#include "engine/library/block_scaled_linear/linear_card_fixture.h"
#include "engine/library/block_scaled_linear/linear_reference.h"

#define COUNT_OF(table) (sizeof(table) / sizeof((table)[0]))
#define INVALID STATUS_INVALID_ARGUMENT
#define CLASS_80 ARITHMETIC_CLASS_SM_80 /* the class of the host table's card */
#define MADE_UP_KERNEL 5u
#define MADE_UP_SCORES_KERNEL 6u
#define MADE_UP_VALUES_KERNEL 7u
#define MADE_UP_BLOCK_KERNEL 8u
#define MADE_UP_SCORES_RECORDS_KERNEL 9u
#define MADE_UP_VALUES_RECORDS_KERNEL 10u
#define MADE_UP_SOFTMAX_KERNEL 11u
#define MADE_UP_WEIGHTED_VALUES_KERNEL 12u
#define MADE_UP_ROW_SCORES_KERNEL 13u
#define MADE_UP_ROW_VALUES_KERNEL 14u
#define MADE_UP_ROW_JOINED_VALUES_KERNEL 15u
#define MADE_UP_SPAN_SCORES_KERNEL 16u
#define MADE_UP_RANK_SCORES_KERNEL 17u
#define MADE_UP_RANK_VALUES_KERNEL 18u
#define RECORDS_POOL_STRIDE \
	2359296u /* 16,384 / 2 entries of 288 bytes (--attention_pool_fp4) */
#define RECORDS_BEYOND 2u /* pool_records is 0 or 1 */
#define UNTOUCHED_BYTE 0xA5
#define CAPTURE_CAPACITY 4096u
#define CARD_MEMORY_BYTES 65536u
#define HEADS DS41F_HEADS_VALUE
#define DIMS DS41F_HEAD_DIMS
/* The model's layout of a launch, laid out by hand in the order of the description's members. */
#define ROWS 8u
#define SESSIONS 3u
#define CONTEXT_LIMIT 16384u
#define STEP_OFFSET 0u
#define QUERIES_OFFSET 144u                     /* 16 + 8 * 16 */
#define RING_OFFSET 524432u                     /* + 8 * 65,536 */
#define POOL_OFFSET 13107344u                   /* + 3 * 4,194,304 */
#define SELECTION_OFFSET 38273168u              /* + 3 * 8,192 * 1,024 */
#define SINKS_OFFSET 38289552u                  /* + 8 * 2,048 */
#define ROTATION_OFFSET 38289808u               /* + 256 */
#define OUTPUT_OFFSET 38295952u                 /* + 8 * 768 */
#define SCORES_OFFSET 38820240u                 /* + 8 * 65,536 */
#define ARENA_BYTES 40130960u                   /* + 8 * 163,840 */
#define THETA_1_OFFSET 256u                     /* of use 1 in a row of the rotation */
#define RING_STRIDE 4194304u                    /* 4,096 slots of 1,024 */
#define POOL_STRIDE 8388608u                    /* 16,384 / 2 entries of 1,024 */
#define HEAD_BLOCKS 8u                          /* 64 heads in blocks of 8 */
#define KEY_TILES 10u                           /* 640 keys in tiles of 64 */
#define DIM_TILES 4u                            /* 512 dims in tiles of 128 */
#define EXACT_KEY_TILES 20u                     /* class 120 in the exact profile: tiles of 32 keys */
#define EXACT_DIM_TILES 4u                      /* and of 128 dims */
#define EXACT_VALUE_HEADS_AT_8_ROWS 2u          /* its value blocks' heads at 8 rows (ds41f_attention_core_records.h) */
#define SOME_FIRST_HEAD 24u
#define SOME_HEAD_COUNT 16u
/* The reference's rows. */
#define TINY_SINK (-200.0f)                     /* exp(-200) is far under a last place of 1 */
#define VALUE_STEPS 2048u                       /* keys' values: (k - 1024) / 512, every one an FP16 number */
#define VALUE_CENTRE 1024
#define VALUE_SCALE 512.0
#define KEY_STREAM 7u
#define RISING_SCORE_CODE 0x5E40u               /* FP16 400: a key 400 along the query scores 17.7 */
#define EXP_ONE 2.718281828459045               /* e, to the last place of a double */
#define EXP_TOLERANCE 4.0e-16
#define EXP_SUBNORMAL_KEPT (-745.0)             /* exp of it: the least subnormal double */
#define EXP_SUBNORMAL_LOST (-746.0)             /* exp of it: zero */
#define EXP_BELOW_OVERFLOW 709.0
#define EXP_OVERFLOWING 710.0
#define UNTOUCHED_WORD 0xA5A5A5A5u              /* four untouched bytes */
#define RISING_KEYS 32u                         /* keys 0 .. 15 score 0, keys 16 .. 31 score 17.7 */
#define RISING_FIRST_KEY 16u
#define FP16_FINITE_COUNT 63488u                /* 2 * (31 * 1,024) */
#define FP16_EXPONENT_ALL_ONES 0x7C00u
#define FP16_SIGN 0x8000u
#define TURN_STREAM 0x21u
#define TURN_KEY        \
	(DS41F_WINDOW - \
	 1u) /* the one key of a row of the turning back: the newest window row */
#define APART_SCORE_CODE 0xCC00u                /* FP16 -16: a key -16 along the query scores -0.7071, p 0.49307 */
#define FILLER_NAME_CAPACITY 32u
#define ORDER_BEYOND 2u
#define ARITHMETIC_CLASS_PAIR 2u
#define CASE_HEAD_BLOCKS 2u /* the heads of two blocks: a grid of two in y */
#define HALF_BLOCK 2u /* at most half a block's heads */
#define NOT_A_FLAG 2 /* output_compact and softmax_once are 0 or 1 */
#define SOFTMAX_ONCE_HEADS 16u
#define ROW_SCORES_THREADS 256u /* two warps a slice of the dims */
#define ROW_SCORES_BYTES \
	74752u /* 4 slices of 64 queries of 272, 640 pointers */
#define ROW_VALUES_THREADS 512u /* sixteen warps of 32 dims */
#define ROW_VALUES_BYTES \
	136448u /* 64 x 1,284, 640 pointers, 16 rings of 3 x 1,024 */
#define ROW_JOINED_BYTES 152832u /* 16 rings of 4 x 1,024 */
#define RANK_SCORES_THREADS 128u /* a warp a slice of the dims */
#define RANK_SCORES_BYTES \
	44032u /* 4 rings of 2 x 4,096, 3 x 2 sums of 1,024, 640 pointers */
#define RANK_VALUES_BYTES \
	74816u /* 16 x 1,284, 640 pointers, 16 rings of 3 x 1,024 */
#define SOFTMAX_ONCE_BYTES 64128u /* 2 tiles of 32,064 */
#define WEIGHTED_BYTES_64_HEADS \
	120064u /* 37,888 + 8 * 10,272: under class 80's 163 KiB a block */
#define WEIGHTED_BYTES_16_HEADS 58432u /* 37,888 + 2 * 10,272 */
/* A rank's step in two launches: 64 dims a block of its values, 40 threads a head. */
#define STEP_ROWS 4u
#define STEP_STRIPS 8u
#define STEP_THREADS_8_HEADS 320u
#define STEP_BYTES_8_HEADS 96032u /* 640 x 128 + 14,112 */
#define STEP_BYTES_16_HEADS 110144u /* 640 x 128 + 2 * 14,112 */

enum launch_dimension { DIMENSION_X, DIMENSION_Y, DIMENSION_Z };

static int failures = 0;
static const char *context_text = "";
static char capture_path[] = "/tmp/anemone_attention_core_test_XXXXXX";
static int capture_descriptor = -1;             /* the temporary file that stands in for the error stream */
static int error_stream_descriptor = -1;        /* a duplicate of descriptor 2, kept to put it back */

static void expect(bool condition, const char *what)
{
    if (!condition) {
        (void)printf("FAILED: %s: %s\n", context_text, what);
        failures++;
    }
}

/* From here on, what is logged goes to the temporary file, from its start. */
static void capture_begin(void)
{
    expect(capture_descriptor >= 0 && fflush(stderr) == 0 && ftruncate(capture_descriptor, 0) == 0 &&
               lseek(capture_descriptor, 0, SEEK_SET) == 0 && dup2(capture_descriptor, STDERR_FILENO) == STDERR_FILENO,
           "the error stream is pointed at the temporary file");
}

/* What was logged since capture_begin, as a string; descriptor 2 is put back. */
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

/* ---- the reference ---- */

static uint16_t key_value(uint32_t key, uint32_t dim)
{
    const uint64_t hash = test_linear_hash(KEY_STREAM, (uint64_t)key * DIMS + dim);
    return ds41f_test_attention_half_bits(((double)(hash % VALUE_STEPS) - VALUE_CENTRE) / VALUE_SCALE);
}

struct exact_row {
    uint16_t queries[DS41F_TEST_ATTENTION_ROW_VALUES];
    uint16_t keys[DS41F_TEST_ATTENTION_KEYS][DIMS];
    float sinks[HEADS];
    float rotation[DS41F_FREQUENCIES * DS41F_PAIR_VALUES];
    double kernel[DS41F_TEST_ATTENTION_ROW_VALUES];
    double reference_order[DS41F_TEST_ATTENTION_ROW_VALUES];
    double exact[DS41F_TEST_ATTENTION_ROW_VALUES];
    struct ds41f_test_attention_row row;
};

/* A row of zero queries, of no key, sinks far under every score, every pair turned by cos, sin. */
static void exact_row_begin(struct exact_row *self, float cosine, float sine)
{
    memset(self, 0, sizeof(*self));
    for (uint32_t head = 0; head < HEADS; head++) {
        self->sinks[head] = TINY_SINK;
    }
    for (uint32_t pair = 0; pair < DS41F_FREQUENCIES; pair++) {
	    self->rotation[(size_t)pair * DS41F_PAIR_VALUES] = cosine;
	    self->rotation[(size_t)pair * DS41F_PAIR_VALUES + 1u] = sine;
    }
    self->row.queries = self->queries;
    self->row.sinks = self->sinks;
    self->row.rotation = self->rotation;
    self->row.head_count = HEADS;
}

static void exact_row_key(struct exact_row *self, uint32_t key)
{
    for (uint32_t dim = 0; dim < DIMS; dim++) {
        self->keys[key][dim] = key_value(key, dim);
    }
    self->row.keys[key] = self->keys[key];
}

static void exact_row_compute(struct exact_row *self)
{
    self->row.form = DS41F_TEST_ATTENTION_KERNEL;
    expect(ds41f_test_attention_core_row(&self->row, self->kernel) == STATUS_OK,
	   "the kernel's form is computed");
    self->row.form = DS41F_TEST_ATTENTION_REFERENCE_ORDER;
    expect(ds41f_test_attention_core_row(&self->row, self->reference_order) ==
		   STATUS_OK,
	   "the reference order's form is computed");
    self->row.form = DS41F_TEST_ATTENTION_EXACT;
    expect(ds41f_test_attention_core_row(&self->row, self->exact) == STATUS_OK,
	   "the exact form is computed");
}

/* Every head's dim of the three forms against what the definition gives exactly: expected (of every head,
 * unrounded). */
static void expect_row(const struct exact_row *self, const double *expected, const char *what)
{
    uint64_t differing = 0;
    for (uint32_t index = 0; index < DS41F_TEST_ATTENTION_ROW_VALUES; index++) {
        const double rounded = test_linear_bfloat16_value(test_linear_bfloat16_nearest(expected[index]));
        differing += self->exact[index] != expected[index] || self->kernel[index] != rounded ||
                             self->reference_order[index] != rounded
                         ? 1u
                         : 0u;
    }
    expect(differing == 0, what);
}

struct boundary {
    double value;
    uint16_t bits;
};

static void test_exponential_and_rounding(void)
{
    context_text = "the reference's exponential and FP16";
    expect(ds41f_test_attention_exp(0.0) == 1.0, "exp(0) is 1");
    const double one = ds41f_test_attention_exp(1.0);
    const double minus_one = ds41f_test_attention_exp(-1.0);
    expect(one > EXP_ONE * (1.0 - EXP_TOLERANCE) && one < EXP_ONE * (1.0 + EXP_TOLERANCE), "exp(1) is e");
    expect(minus_one * EXP_ONE > 1.0 - EXP_TOLERANCE && minus_one * EXP_ONE < 1.0 + EXP_TOLERANCE, "exp(-1) is 1/e");
    expect(ds41f_test_attention_exp(EXP_SUBNORMAL_KEPT) > 0.0 && ds41f_test_attention_exp(EXP_SUBNORMAL_LOST) == 0.0,
           "the subnormal end");
    const double above = ds41f_test_attention_exp(EXP_OVERFLOWING);
    const double below = ds41f_test_attention_exp(EXP_BELOW_OVERFLOW);
    expect(above > 0.0 && above + above == above && below + below != below, "an infinity above 709.78 alone");
    static const struct boundary boundaries[] = {
        {1.0, 0x3C00u}, {1.0 + 0x1p-11, 0x3C00u}, {1.0 + 0x3p-11, 0x3C02u}, {65504.0, 0x7BFFu},
        {65519.0, 0x7BFFu}, {65520.0, 0x7C00u}, {-65520.0, 0xFC00u}, {0x1p-24, 0x0001u}, {0x1p-25, 0x0000u},
        {0x3p-26, 0x0001u}, {-0x1p-26, 0x8000u}, {0x1p-14 - 0x1p-25, 0x0400u}, {0x3p-25, 0x0002u}, {-0.0, 0x8000u},
    };
    for (size_t index = 0; index < COUNT_OF(boundaries); index++) {
        expect(ds41f_test_attention_half_bits(boundaries[index].value) == boundaries[index].bits,
               "a boundary of FP16 rounds as IEEE 754 says");
    }
    uint32_t finite_count = 0;
    uint32_t back_count = 0;
    for (uint32_t bits = 0; bits <= UINT16_MAX; bits++) {
        if ((bits & FP16_EXPONENT_ALL_ONES) != FP16_EXPONENT_ALL_ONES) {
            finite_count++;
            back_count += ds41f_test_attention_half_bits(ds41f_test_attention_core_half_value((uint16_t)bits)) == bits ?
                1u : 0u;
        }
    }
    expect(finite_count == FP16_FINITE_COUNT && back_count == FP16_FINITE_COUNT,
           "every finite FP16 number rounds back to its bits");
    expect(ds41f_test_attention_half_bits(ds41f_test_attention_core_half_value(FP16_EXPONENT_ALL_ONES | 1u)) ==
               DS41F_TEST_ATTENTION_HALF_NOT_A_NUMBER,
           "a not-a-number stays one");
}

static void test_exact_rows(void)
{
    static struct exact_row self;
    static double expected[DS41F_TEST_ATTENTION_ROW_VALUES];
    context_text = "the reference's exact rows";
    /* one key: p = 1, the sink adds nothing: the output is the key in every head */
    exact_row_begin(&self, 1.0f, 0.0f);
    exact_row_key(&self, DS41F_WINDOW - 1u);
    exact_row_compute(&self);
    for (uint32_t index = 0; index < DS41F_TEST_ATTENTION_ROW_VALUES; index++) {
	    expected[index] = ds41f_test_attention_core_half_value(
		    self.keys[DS41F_WINDOW - 1u][index % DIMS]);
    }
    expect_row(&self, expected, "one key: the output is the key");
    self.keys[DS41F_WINDOW - 1u][0] ^= 1u;
    exact_row_compute(&self);
    expect(self.exact[0] != expected[0] && self.exact[DIMS] != expected[DIMS],
           "one stored word of the key changed: the output changes in every head");
    /* two keys of one score, one in the window and one in the pool: their mean */
    exact_row_begin(&self, 1.0f, 0.0f);
    exact_row_key(&self, 0);
    exact_row_key(&self, DS41F_TEST_ATTENTION_KEYS - 1u);
    exact_row_compute(&self);
    for (uint32_t index = 0; index < DS41F_TEST_ATTENTION_ROW_VALUES; index++) {
	    expected[index] =
		    (ds41f_test_attention_core_half_value(
			     self.keys[0][index % DIMS]) +
		     ds41f_test_attention_core_half_value(
			     self.keys[DS41F_TEST_ATTENTION_KEYS - 1u][index % DIMS])) /
		    (double)DS41F_PAIR_VALUES;
    }
    expect_row(&self, expected, "two keys of one score: their mean");
    /* a sink of the key's score: half the key; a quarter turn: (x0, x1) to (x1, -x0) */
    exact_row_begin(&self, 0.0f, 1.0f);
    exact_row_key(&self, DS41F_WINDOW);
    for (uint32_t head = 0; head < HEADS; head++) {
        self.sinks[head] = 0.0f;
    }
    exact_row_compute(&self);
    for (uint32_t dim = 0; dim < DIMS; dim++) {
	    const uint32_t source = dim < DS41F_FIRST_ROTATED_DIM ? dim :
								    dim ^ 1u;
	    const double half = ds41f_test_attention_core_half_value(
					self.keys[DS41F_WINDOW][source]) /
				(double)DS41F_PAIR_VALUES;
	    for (uint32_t head = 0; head < HEADS; head++) {
		    expected[head * DIMS + dim] =
			    dim >= DS41F_FIRST_ROTATED_DIM &&
					    dim % DS41F_PAIR_VALUES != 0 ?
				    -half :
				    half;
	    }
    }
    expect_row(&self, expected, "a sink of the key's score, turned a quarter: half the key, its pairs turned");
    /* the maximum rises by more than the step from group 0 to group 1: the kernel's form rescales */
    exact_row_begin(&self, 1.0f, 0.0f);
    for (uint32_t head = 0; head < HEADS; head++) {
        self.queries[(size_t)head * DIMS] = ds41f_test_attention_half_bits(1.0);
    }
    for (uint32_t key = 0; key < RISING_KEYS; key++) {
        exact_row_key(&self, key);
        self.keys[key][0] = key >= RISING_FIRST_KEY ? RISING_SCORE_CODE : 0u;
    }
    exact_row_compute(&self);
    struct ds41f_test_attention_distance distance = {0};
    uint16_t kernel_bits[DS41F_TEST_ATTENTION_ROW_VALUES];
    for (uint32_t index = 0; index < DS41F_TEST_ATTENTION_ROW_VALUES; index++) {
        kernel_bits[index] = test_linear_bfloat16_nearest(self.kernel[index]);
    }
    ds41f_test_attention_distance_add(&distance, kernel_bits, self.exact, DS41F_TEST_ATTENTION_ROW_VALUES);
    expect(ds41f_test_attention_core_within(&distance, DS41F_TEST_ATTENTION_TOLERANCE) &&
               !ds41f_test_attention_core_within(&distance, 0.0) && distance.largest_places <= 1,
           "a rescaled row: its two forms differ by the rounding to bfloat16, a place at most");
    struct ds41f_test_attention_distance reference_order = {0};
    for (uint32_t index = 0; index < DS41F_TEST_ATTENTION_ROW_VALUES; index++) {
        kernel_bits[index] = test_linear_bfloat16_nearest(self.reference_order[index]);
    }
    ds41f_test_attention_distance_add(&reference_order, kernel_bits, self.exact, DS41F_TEST_ATTENTION_ROW_VALUES);
    expect(ds41f_test_attention_core_within(&reference_order, DS41F_TEST_ATTENTION_TOLERANCE) &&
               reference_order.largest_places <= 1,
           "a rescaled row in the reference order's form: within a place of the definition");
    struct ds41f_test_attention_distance same = {0};
    ds41f_test_attention_distance_add(&same, kernel_bits, self.kernel, DS41F_TEST_ATTENTION_ROW_VALUES);
    expect(ds41f_test_attention_core_within(&same, 0.0) && same.equal_count == DS41F_TEST_ATTENTION_ROW_VALUES &&
               same.largest_places == 0,
           "a row against itself: no distance");
    self.row.first_head = HEADS;
    self.row.head_count = 1u;
    expect(ds41f_test_attention_core_row(&self.row, self.kernel) == INVALID &&
               ds41f_test_attention_core_row(NULL, self.kernel) == INVALID,
           "heads beyond the 64 and a missing row are refused");
}

/* Two keys of scores 0 and -0.7071: p = 1 and 0.49307, which FP16 and bfloat16 round apart. Each kernel's form is
 * (key 0 + w key 1) / (1 + p + exp(sink)) rounded to bfloat16 with its own w, the exact form with p itself; the
 * angle of 0 turns nothing back. */
static void test_weights_apart(void)
{
    static struct exact_row self;
    context_text = "the reference's two weights";
    exact_row_begin(&self, 1.0f, 0.0f);
    for (uint32_t head = 0; head < HEADS; head++) {
        self.queries[(size_t)head * DIMS] = ds41f_test_attention_half_bits(1.0);
    }
    exact_row_key(&self, 0);
    exact_row_key(&self, 1u);
    self.keys[0][0] = 0;
    self.keys[1u][0] = APART_SCORE_CODE;
    exact_row_compute(&self);
    const double probability = ds41f_test_attention_exp(
	    ds41f_test_attention_core_half_value(APART_SCORE_CODE) *
	    (double)DS41F_ATTENTION_CORE_SCALE);
    const double scale = (double)DS41F_ATTENTION_CORE_WEIGHT_SCALE;
    const double weights[] = {
        ds41f_test_attention_core_half_value(ds41f_test_attention_half_bits(probability)),
        ds41f_test_attention_core_half_value(ds41f_test_attention_half_bits(
            test_linear_bfloat16_value(test_linear_bfloat16_nearest(probability)) * scale)) / scale};
    const double denominator = 1.0 + probability + ds41f_test_attention_exp((double)TINY_SINK);
    uint64_t differing = 0, apart = 0;
    for (uint32_t index = 0; index < DS41F_TEST_ATTENTION_ROW_VALUES; index++) {
        const double first = ds41f_test_attention_core_half_value(self.keys[0][index % DIMS]);
        const double second = ds41f_test_attention_core_half_value(self.keys[1u][index % DIMS]);
        const double kernel = (first + weights[0] * second) / denominator;
        const double reference_order = (first + weights[1u] * second) / denominator;
        differing += self.kernel[index] != test_linear_bfloat16_value(test_linear_bfloat16_nearest(kernel)) ||
                             self.reference_order[index] !=
                                 test_linear_bfloat16_value(test_linear_bfloat16_nearest(reference_order)) ||
                             self.exact[index] != (first + probability * second) / denominator
                         ? 1u
                         : 0u;
        apart += self.kernel[index] != self.reference_order[index] ? 1u : 0u;
    }
    expect(weights[0] != weights[1u] && differing == 0 && apart != 0,
           "each form weighs the second key with its own rounding of p, and the two forms differ");
}

/* The turning back of a row of one key (the output is the key) by pairs found where the record header's form,
 * written out here, and form give other bfloat16 bits in part: the reference holds the record header's. */
static void test_turn_contraction(void)
{
    static struct exact_row self;
    context_text = "the turning back's contraction";
    for (uint32_t form = DS41F_TEST_ATTENTION_TURN_OTHER; form < DS41F_TEST_ATTENTION_TURN_FORMS; form++) {
	    for (uint32_t part = 0; part < DS41F_PAIR_VALUES; part++) {
		    float pair[DS41F_PAIR_VALUES] = { 0.0f, 0.0f };
		    float angle[DS41F_PAIR_VALUES] = { 0.0f, 0.0f };
		    expect(ds41f_test_attention_turn_case(
				   TURN_STREAM + form * DS41F_PAIR_VALUES +
					   part,
				   part, (enum ds41f_test_attention_turn_form)form,
				   pair, angle),
			   "a pair whose bits tell the forms apart is found");
		    const float documented[DS41F_PAIR_VALUES] = {
			    fmaf(pair[0], angle[0], pair[1] * angle[1]),
			    fmaf(pair[1], angle[0], -(pair[0] * angle[1]))
		    };
		    const float other = ds41f_test_attention_turn_back(
			    pair[0], pair[1], angle[0], angle[1], part,
			    (enum ds41f_test_attention_turn_form)form);
		    exact_row_begin(&self, angle[0], angle[1]);
		    exact_row_key(&self, TURN_KEY);
		    for (uint32_t value = 0; value < DS41F_PAIR_VALUES;
			 value++) {
			    self.keys[TURN_KEY][DS41F_FIRST_ROTATED_DIM + value] =
				    ds41f_test_attention_half_bits(pair[value]);
		    }
		    exact_row_compute(&self);
		    uint64_t differing = 0;
		    for (uint32_t head = 0; head < HEADS; head++) {
			    const double *const turned =
				    self.kernel + (size_t)head * DIMS +
				    DS41F_FIRST_ROTATED_DIM;
			    for (uint32_t value = 0; value < DS41F_PAIR_VALUES;
				 value++) {
				    const uint16_t expected =
					    test_linear_bfloat16_nearest(
						    (double)documented[value]);
				    differing +=
					    turned[value] !=
							    test_linear_bfloat16_value(
								    expected) ?
						    1u :
						    0u;
			    }
		    }
		    expect(differing == 0 &&
				   test_linear_bfloat16_nearest(
					   (double)other) !=
					   test_linear_bfloat16_nearest(
						   (double)documented[part]),
			   "the reference turns back as the record header says, which the other form does not give");
	    }
    }
}

/* ---- the launch ---- */

static struct ds41f_attention_core_kernels made_up_kernels = {
	MADE_UP_KERNEL,
	MADE_UP_SCORES_KERNEL,
	MADE_UP_VALUES_KERNEL,
	MADE_UP_BLOCK_KERNEL,
	MADE_UP_SCORES_RECORDS_KERNEL,
	MADE_UP_VALUES_RECORDS_KERNEL,
	MADE_UP_SOFTMAX_KERNEL,
	MADE_UP_WEIGHTED_VALUES_KERNEL,
	MADE_UP_ROW_SCORES_KERNEL,
	MADE_UP_ROW_VALUES_KERNEL,
	MADE_UP_ROW_JOINED_VALUES_KERNEL,
	MADE_UP_SPAN_SCORES_KERNEL,
	MADE_UP_RANK_SCORES_KERNEL,
	MADE_UP_RANK_VALUES_KERNEL
};

static struct ds41f_attention_core_description model_description(void)
{
	return (struct ds41f_attention_core_description){
		.step = { STEP_OFFSET, QUERIES_OFFSET - STEP_OFFSET },
		.queries = { QUERIES_OFFSET, RING_OFFSET - QUERIES_OFFSET },
		.ring = { RING_OFFSET, POOL_OFFSET - RING_OFFSET },
		.pool = { POOL_OFFSET, SELECTION_OFFSET - POOL_OFFSET },
		.selection = { SELECTION_OFFSET,
			       SINKS_OFFSET - SELECTION_OFFSET },
		.sinks = { SINKS_OFFSET, ROTATION_OFFSET - SINKS_OFFSET },
		.rotation = { ROTATION_OFFSET,
			      OUTPUT_OFFSET - ROTATION_OFFSET },
		.output = { OUTPUT_OFFSET, SCORES_OFFSET - OUTPUT_OFFSET },
		.scores = { SCORES_OFFSET, ARENA_BYTES - SCORES_OFFSET },
		.row_count = ROWS,
		.session_capacity = SESSIONS,
		.context_token_limit = CONTEXT_LIMIT,
		.pool_ratio = DS41F_POOLED_RATIO,
		.first_head = 0,
		.head_count = HEADS,
	};
}

/* A launch of `kernel` on grid (rows, grid_rows, grid_tiles), its blocks of `threads` threads and shared memory,
 * and the record. */
static void expect_launch(const struct kernel_launch *launch, uint32_t kernel,
			  uint32_t rows, uint32_t grid_rows,
			  uint32_t grid_tiles, uint32_t threads,
			  uint32_t shared_bytes,
			  const struct ds41f_attention_core_arguments_record *record,
			  const char *what)
{
	static const unsigned char zeros[LAUNCH_ARGUMENT_BYTES] = { 0 };
	expect(launch->kernel == kernel && launch->grid[DIMENSION_X] == rows &&
		       launch->grid[DIMENSION_Y] == grid_rows &&
		       launch->grid[DIMENSION_Z] == grid_tiles &&
		       launch->block[DIMENSION_X] == threads &&
		       launch->block[DIMENSION_Y] == 1u &&
		       launch->block[DIMENSION_Z] == 1u &&
		       launch->dynamic_shared_byte_count == shared_bytes &&
		       launch->argument_byte_count ==
			       DS41F_ATTENTION_CORE_ARGUMENT_BYTES &&
		       launch->branch == LAUNCH_CHAIN &&
		       memcmp(launch->argument, record, sizeof(*record)) == 0 &&
		       memcmp(launch->argument + sizeof(*record), zeros,
			      sizeof(zeros) - sizeof(*record)) == 0,
	       what);
}

/* The order's launches of description, each record record with its heads_per_block (heads_per_block[launch]). */
static uint32_t
launches_of(const struct ds41f_attention_core_description *description,
	    struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES])
{
    uint32_t count = 0;
    memset(launches, UNTOUCHED_BYTE,
	   DS41F_ATTENTION_CORE_MOST_LAUNCHES * sizeof(launches[0]));
    return ds41f_attention_core_prepare(description, ARENA_BYTES, &made_up_kernels,
				  launches, &count) == STATUS_OK ?
		   count :
		   0u;
}

static void expect_refused(const struct ds41f_attention_core_description *description,
			   uint64_t arena_byte_count,
			   const struct ds41f_attention_core_kernels *kernels,
			   const char *words, const char *what);

/* most_heads_per_block (--tp_core_heads): the reference order's blocks of at most so many heads, 8 rows of a TP rank's
 * 16 heads: scores and values each two blocks of 8 heads where the rule gives one of 16; 0 the rule; 4 refused. */
static void test_most_heads(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_description description = model_description();
	context_text = "the most heads a block";
	description.order = LINEAR_ORDER_REFERENCE;
	description.head_count = CASE_HEAD_BLOCKS * DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
	expect(launches_of(&description, launches) ==
			       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       launches[0].grid[DIMENSION_Y] == 1u &&
		       launches[1].grid[DIMENSION_Y] == 1u,
	       "the rule: 8 rows of 16 heads, a block of 16 heads in either launch");
	description.most_heads_per_block = DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
	struct ds41f_attention_core_arguments_record scores_record, values_record;
	expect(launches_of(&description, launches) ==
			       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       launches[0].grid[DIMENSION_Y] == CASE_HEAD_BLOCKS &&
		       launches[1].grid[DIMENSION_Y] == CASE_HEAD_BLOCKS &&
		       launches[0].dynamic_shared_byte_count ==
			       DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(1u) &&
		       launches[1].dynamic_shared_byte_count ==
			       DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(1u),
	       "at most 8: two blocks of 8 heads in either launch, the shared memory of one tile");
	memcpy(&scores_record, launches[0].argument, sizeof(scores_record));
	memcpy(&values_record, launches[1].argument, sizeof(values_record));
	expect(scores_record.heads_per_block ==
			       DS41F_ATTENTION_CORE_HEADS_PER_BLOCK &&
		       values_record.heads_per_block ==
			       DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
	       "at most 8: each record names 8 heads a block");
	description.most_heads_per_block = DS41F_ATTENTION_CORE_HEADS_PER_BLOCK / HALF_BLOCK;
	struct kernel_launch untouched;
	memset(&untouched, UNTOUCHED_BYTE, sizeof(untouched));
	expect(launches_of(&description, launches) == 0u &&
		       memcmp(&launches[0], &untouched, sizeof(untouched)) == 0,
	       "at most 4: refused, nothing written");
}

/* step_row_first (--span_core): a launch over the step's rows from there on: the record names it and the step area must
 * hold the rows ahead of the launch's too; the block core takes none. */
static void test_rows_ahead(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_arguments_record record;
	struct ds41f_attention_core_description description = model_description();
	context_text = "a span of a chunk's rows";
	description.order = LINEAR_ORDER_REFERENCE;
	description.row_count = ROWS / HALF_BLOCK;
	description.step_row_first = ROWS - description.row_count;
	expect(launches_of(&description, launches) ==
			       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       launches[0].grid[DIMENSION_X] == description.row_count,
	       "the chunk's last rows: the step area holds them, a block a row of the span");
	memcpy(&record, launches[1].argument, sizeof(record));
	expect(record.step_row_first == description.step_row_first,
	       "the record names the span's first row");
	description.step_row_first++;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels,
		       "the launches touch",
		       "a row past the step area");
	description = model_description();
	description.pool_ratio = 0;
	description.window_mode = DS41F_ATTENTION_CORE_WINDOW_BLOCK;
	description.row_count = 1u;
	description.step_row_first = 1u;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels, "window 1,",
		       "the block core behind other rows");
}

/* The three launches of the softmax once a row over `heads` heads, the last one's blocks of weighted_heads. */
static void
expect_softmax_once(const struct ds41f_attention_core_description *description,
		    uint32_t weighted_heads, uint32_t weighted_bytes,
		    const char *what)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch plain[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_description without = *description;
	struct ds41f_attention_core_arguments_record record;
	const uint32_t heads = description->head_count;
	without.softmax_once = 0;
	const uint32_t plain_count = launches_of(&without, plain);
	const uint32_t count = launches_of(description, launches);
	expect(plain_count == DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       count == DS41F_ATTENTION_CORE_MOST_LAUNCHES &&
		       memcmp(&launches[0], &plain[0], sizeof(plain[0])) == 0,
	       what);
	memcpy(&record, plain[1].argument, sizeof(record));
	record.heads_per_block = SOFTMAX_ONCE_HEADS;
	expect_launch(&launches[1], MADE_UP_SOFTMAX_KERNEL,
		      description->row_count, heads / SOFTMAX_ONCE_HEADS, 1u,
		      DS41F_ATTENTION_CORE_VALUE_THREADS, SOFTMAX_ONCE_BYTES,
		      &record, "the softmax: blocks of 16 heads, once a row");
	record.heads_per_block = weighted_heads;
	expect_launch(&launches[DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES],
		      MADE_UP_WEIGHTED_VALUES_KERNEL, description->row_count,
		      heads / weighted_heads, DIM_TILES,
		      DS41F_ATTENTION_CORE_VALUE_THREADS, weighted_bytes,
		      &record, "the values of its weights");
}

/* Where softmax_once does not apply. */
enum softmax_elsewhere {
	ELSEWHERE_FIXED_ORDER,
	ELSEWHERE_RECORDS,
	ELSEWHERE_HEADS_CAPPED,
	ELSEWHERE_HEADS_APART,
	ELSEWHERE_CLASS_120,
	ELSEWHERE_CLASS_120_NATIVE,
	ELSEWHERE_CASES
};

/* softmax_once (--core_softmax_once): the scores as they are, the softmax's launch and the values of its weights, 64
 * heads a value block where they divide the heads, 16 else; the window alone too. Wherever it does not apply (the
 * fixed order, FP4 records, a cap on a block's heads, heads in no whole block of 16, class 120, its kernels not
 * prepared) the launches are those without it. */
static void test_softmax_once(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch plain[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_description base = model_description();
	context_text = "the softmax once a row";
	base.order = LINEAR_ORDER_REFERENCE;
	base.arithmetic_class = ARITHMETIC_CLASS_SM_80;
	base.softmax_once = 1;
	expect_softmax_once(&base, HEADS, WEIGHTED_BYTES_64_HEADS,
			    "64 heads: three launches, the scores' unchanged");
	struct ds41f_attention_core_description description = base;
	description.first_head = SOME_FIRST_HEAD;
	description.head_count = SOME_HEAD_COUNT;
	expect_softmax_once(
		&description, SOME_HEAD_COUNT, WEIGHTED_BYTES_16_HEADS,
		"a rank's 16 heads: three launches, a value block of 16");
	description = base;
	description.pool_ratio = 0;
	expect_softmax_once(&description, HEADS, WEIGHTED_BYTES_64_HEADS,
			    "the window alone: three launches");
	struct ds41f_attention_core_description elsewhere[ELSEWHERE_CASES];
	for (size_t index = 0; index < COUNT_OF(elsewhere); index++) {
		elsewhere[index] = base;
	}
	elsewhere[ELSEWHERE_FIXED_ORDER].order = LINEAR_ORDER_FIXED;
	elsewhere[ELSEWHERE_RECORDS].pool_records = 1;
	elsewhere[ELSEWHERE_RECORDS].pool.byte_count =
		(uint64_t)SESSIONS * RECORDS_POOL_STRIDE;
	elsewhere[ELSEWHERE_HEADS_CAPPED].most_heads_per_block =
		SOFTMAX_ONCE_HEADS;
	elsewhere[ELSEWHERE_HEADS_APART].head_count = SOME_FIRST_HEAD;
	elsewhere[ELSEWHERE_CLASS_120].arithmetic_class =
		ARITHMETIC_CLASS_SM_120;
	elsewhere[ELSEWHERE_CLASS_120_NATIVE].arithmetic_class =
		ARITHMETIC_CLASS_SM_120_NATIVE;
	for (size_t index = 0; index < COUNT_OF(elsewhere); index++) {
		description = elsewhere[index];
		description.softmax_once = 0;
		const uint32_t count = launches_of(&description, plain);
		expect(count != 0 &&
			       launches_of(&elsewhere[index], launches) ==
				       count &&
			       memcmp(launches, plain, sizeof(plain)) == 0,
		       "where it does not apply: the launches without it");
	}
	struct ds41f_attention_core_kernels unprepared = made_up_kernels;
	uint32_t count = 0;
	unprepared.attention_core_weighted_values = BACKEND_NO_KERNEL;
	expect(ds41f_attention_core_prepare(&base, ARENA_BYTES, &unprepared,
					    launches, &count) == STATUS_OK &&
		       count == DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       launches[1].kernel == MADE_UP_VALUES_KERNEL,
	       "a kernel of its not prepared: the launches without it");
	description = base;
	description.softmax_once = NOT_A_FLAG;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels,
		       "softmax_once 2: 0 or 1", "softmax_once 2 refused");
}

/* row_blocks (--core_row_blocks): a block a row for the scores, the softmax's launch as it is, a block a row for the
 * values. Wherever it does not apply (no softmax once a row, fewer heads than the model's, FP4 records, a kernel of
 * its not prepared) the launches are those without it. */
static void test_row_blocks(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch plain[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch joined[1];
	struct ds41f_attention_core_arguments_record record;
	struct ds41f_attention_core_description base = model_description();
	context_text = "a block a row";
	base.order = LINEAR_ORDER_REFERENCE;
	base.arithmetic_class = ARITHMETIC_CLASS_SM_80;
	base.softmax_once = 1;
	const uint32_t plain_count = launches_of(&base, plain);
	base.row_blocks = 1;
	const uint32_t count = launches_of(&base, launches);
	expect(plain_count == DS41F_ATTENTION_CORE_MOST_LAUNCHES &&
		       count == plain_count &&
		       memcmp(&launches[1], &plain[1], sizeof(plain[1])) == 0,
	       "three launches, the softmax's unchanged");
	memcpy(&record, plain[0].argument, sizeof(record));
	record.heads_per_block = HEADS;
	expect_launch(&launches[0], MADE_UP_ROW_SCORES_KERNEL, base.row_count,
		      1u, 1u, ROW_SCORES_THREADS, ROW_SCORES_BYTES, &record,
		      "the scores: a block a row");
	expect_launch(&launches[DS41F_ATTENTION_CORE_SOFTMAX_LAUNCHES],
		      MADE_UP_ROW_VALUES_KERNEL, base.row_count, 1u, 1u,
		      ROW_VALUES_THREADS, ROW_VALUES_BYTES, &record,
		      "the values: a block a row");
	memcpy(&joined[0], &launches[0], sizeof(joined[0]));
	base.row_blocks = DS41F_ATTENTION_CORE_ROWS_JOINED;
	expect(launches_of(&base, launches) ==
			       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       memcmp(&launches[0], &joined[0], sizeof(joined[0])) == 0,
	       "joined: two launches, the scores' unchanged");
	expect_launch(&launches[1], MADE_UP_ROW_JOINED_VALUES_KERNEL,
		      base.row_count, 1u, 1u, ROW_VALUES_THREADS,
		      ROW_JOINED_BYTES, &record,
		      "joined: the softmax and the values, a block a row");
	memcpy(&joined[0], &launches[1], sizeof(joined[0]));
	base.row_blocks = DS41F_ATTENTION_CORE_ROWS_SPAN;
	expect(launches_of(&base, launches) ==
			       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       memcmp(&launches[1], &joined[0], sizeof(joined[0])) == 0,
	       "a span: two launches, the values' as joined");
	expect_launch(&launches[0], MADE_UP_SPAN_SCORES_KERNEL, base.row_count,
		      1u, DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS,
		      ROW_SCORES_THREADS, ROW_SCORES_BYTES, &record,
		      "a span: the scores, two blocks a row");
	struct ds41f_attention_core_description elsewhere[] = { base, base,
								base };
	elsewhere[0].softmax_once = 0;
	elsewhere[1].first_head = SOME_FIRST_HEAD;
	elsewhere[1].head_count = SOME_HEAD_COUNT;
	elsewhere[COUNT_OF(elsewhere) - 1u].arithmetic_class =
		ARITHMETIC_CLASS_SM_120_NATIVE;
	for (size_t index = 0; index < COUNT_OF(elsewhere); index++) {
		struct ds41f_attention_core_description without =
			elsewhere[index];
		without.row_blocks = 0;
		const uint32_t without_count = launches_of(&without, plain);
		expect(without_count != 0 &&
			       launches_of(&elsewhere[index], launches) ==
				       without_count &&
			       memcmp(launches, plain, sizeof(plain)) == 0,
		       "where it does not apply: the launches without it");
	}
	struct ds41f_attention_core_kernels unprepared = made_up_kernels;
	uint32_t unprepared_count = 0;
	unprepared.attention_core_row_values = BACKEND_NO_KERNEL;
	expect(ds41f_attention_core_prepare(&base, ARENA_BYTES, &unprepared,
					    launches,
					    &unprepared_count) == STATUS_OK &&
		       launches[0].kernel == MADE_UP_SCORES_KERNEL,
	       "a kernel of its not prepared: the launches without it");
	unprepared = made_up_kernels;
	unprepared.attention_core_row_joined_values = BACKEND_NO_KERNEL;
	expect(ds41f_attention_core_prepare(&base, ARENA_BYTES, &unprepared,
					    launches,
					    &unprepared_count) == STATUS_OK &&
		       launches[0].kernel == MADE_UP_SCORES_KERNEL,
	       "the joined kernel not prepared: the launches without it");
	unprepared = made_up_kernels;
	unprepared.attention_core_span_scores = BACKEND_NO_KERNEL;
	expect(ds41f_attention_core_prepare(&base, ARENA_BYTES, &unprepared,
					    launches,
					    &unprepared_count) == STATUS_OK &&
		       launches[0].kernel == MADE_UP_SCORES_KERNEL,
	       "the span's kernel not prepared: the launches without it");
	base.row_blocks = DS41F_ATTENTION_CORE_ROWS_JOINED;
	expect(ds41f_attention_core_prepare(&base, ARENA_BYTES, &unprepared,
					    launches,
					    &unprepared_count) == STATUS_OK &&
		       launches[0].kernel == MADE_UP_ROW_SCORES_KERNEL,
	       "which the joined form does not need");
	base.row_blocks = DS41F_ATTENTION_CORE_ROWS_RANK + 1u;
	expect_refused(&base, ARENA_BYTES, &made_up_kernels,
		       "row_blocks 5: 0 to 4", "row_blocks 5 refused");
}

/* DS41F_ATTENTION_CORE_ROWS_RANK: the 16 heads of a tensor split's rank by two launches, whichever heads they are;
 * elsewhere the launches without it. */
static void test_rank_blocks(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch plain[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_arguments_record record;
	struct ds41f_attention_core_description base = model_description();
	context_text = "a rank's row form";
	base.order = LINEAR_ORDER_REFERENCE;
	base.arithmetic_class = ARITHMETIC_CLASS_SM_80;
	base.softmax_once = 1;
	base.first_head = SOME_FIRST_HEAD;
	base.head_count = SOME_HEAD_COUNT;
	expect(launches_of(&base, plain) == DS41F_ATTENTION_CORE_MOST_LAUNCHES,
	       "three launches without it");
	base.row_blocks = DS41F_ATTENTION_CORE_ROWS_RANK;
	expect(launches_of(&base, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "two launches");
	memcpy(&record, plain[0].argument, sizeof(record));
	record.heads_per_block = SOME_HEAD_COUNT;
	expect_launch(&launches[0], MADE_UP_RANK_SCORES_KERNEL, base.row_count,
		      1u, DS41F_ATTENTION_CORE_SPAN_SCORE_BLOCKS,
		      RANK_SCORES_THREADS, RANK_SCORES_BYTES, &record,
		      "the scores: two blocks a row");
	expect_launch(&launches[1], MADE_UP_RANK_VALUES_KERNEL, base.row_count,
		      1u, 1u, ROW_VALUES_THREADS, RANK_VALUES_BYTES, &record,
		      "the softmax and the values: a block a row");
	struct ds41f_attention_core_description elsewhere[] = { base, base,
								base };
	elsewhere[0].softmax_once = 0;
	elsewhere[1].first_head = 0;
	elsewhere[1].head_count = HEADS;
	elsewhere[COUNT_OF(elsewhere) - 1u].arithmetic_class =
		ARITHMETIC_CLASS_SM_120_NATIVE;
	for (size_t index = 0; index < COUNT_OF(elsewhere); index++) {
		struct ds41f_attention_core_description without =
			elsewhere[index];
		without.row_blocks = 0;
		const uint32_t without_count = launches_of(&without, plain);
		expect(without_count != 0 &&
			       launches_of(&elsewhere[index], launches) ==
				       without_count &&
			       memcmp(launches, plain, sizeof(plain)) == 0,
		       "where it does not apply: the launches without it");
	}
	for (uint32_t kernel = 0; kernel <= 1u; kernel++) {
		struct ds41f_attention_core_kernels unprepared =
			made_up_kernels;
		uint32_t count = 0;
		*(kernel == 0 ? &unprepared.attention_core_rank_scores :
				&unprepared.attention_core_rank_values) =
			BACKEND_NO_KERNEL;
		expect(ds41f_attention_core_prepare(&base, ARENA_BYTES,
						    &unprepared, launches,
						    &count) == STATUS_OK &&
			       count == DS41F_ATTENTION_CORE_MOST_LAUNCHES &&
			       launches[0].kernel == MADE_UP_SCORES_KERNEL,
		       "a kernel of its not prepared: the launches without it");
	}
}

/* The launches of a step's prepare: count, 0 where it refuses. */
static uint32_t step_launches_of(
	const struct ds41f_attention_core_description *description,
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES])
{
	uint32_t count = 0;
	memset(launches, UNTOUCHED_BYTE,
	       DS41F_ATTENTION_CORE_MOST_LAUNCHES * sizeof(launches[0]));
	return ds41f_attention_core_step_prepare(description, ARENA_BYTES,
						 &made_up_kernels, launches,
						 &count) == STATUS_OK ?
		       count :
		       0u;
}

/* Where a step keeps the launches of every other program. */
enum step_elsewhere {
	STEP_ELSEWHERE_ORDER,
	STEP_ELSEWHERE_CLASS,
	STEP_ELSEWHERE_HEADS,
	STEP_ELSEWHERE_OUTPUT,
	STEP_ELSEWHERE_POOL,
	STEP_ELSEWHERE_SCORES,
	STEP_ELSEWHERE_CASES
};

/* ds41f_attention_core_step_prepare: a rank's 16 heads of a pooled step in the fixed order on class 80 by the
 * reference order's scores and the fixed order's kernel over strips of the values, one tile of 8 heads a block below 5
 * rows, both from there on. Every other description: ds41f_attention_core_prepare's launches. */
static void test_step(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch plain[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_arguments_record record;
	struct ds41f_attention_core_description base = model_description();
	context_text = "a rank's step";
	base.arithmetic_class = ARITHMETIC_CLASS_SM_80;
	base.first_head = SOME_FIRST_HEAD;
	base.head_count = SOME_HEAD_COUNT;
	base.output_compact = 1;
	for (uint32_t rows = STEP_ROWS; rows <= STEP_ROWS + 1u; rows++) {
		const bool is_wide = rows > STEP_ROWS;
		struct ds41f_attention_core_description split = base;
		base.row_count = rows;
		split.row_count = rows;
		split.order = LINEAR_ORDER_REFERENCE;
		split.most_heads_per_block = SOME_HEAD_COUNT;
		expect(launches_of(&split, plain) ==
				       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
			       step_launches_of(&base, launches) ==
				       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
			       memcmp(&launches[0], &plain[0],
				      sizeof(plain[0])) == 0,
		       "two launches, the first the reference order's scores");
		memcpy(&record, plain[1].argument, sizeof(record));
		record.heads_per_block =
			is_wide ? SOME_HEAD_COUNT :
				  DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
		expect_launch(
			&launches[1], MADE_UP_KERNEL, rows,
			is_wide ? 1u : CASE_HEAD_BLOCKS, STEP_STRIPS,
			is_wide ? CASE_HEAD_BLOCKS * STEP_THREADS_8_HEADS :
				  STEP_THREADS_8_HEADS,
			is_wide ? STEP_BYTES_16_HEADS : STEP_BYTES_8_HEADS,
			&record, "the values: strips of 64 dims");
	}
	struct ds41f_attention_core_description elsewhere[STEP_ELSEWHERE_CASES];
	for (size_t index = 0; index < COUNT_OF(elsewhere); index++)
		elsewhere[index] = base;
	elsewhere[STEP_ELSEWHERE_ORDER].order = LINEAR_ORDER_REFERENCE;
	elsewhere[STEP_ELSEWHERE_CLASS].arithmetic_class =
		ARITHMETIC_CLASS_SM_120_NATIVE;
	elsewhere[STEP_ELSEWHERE_HEADS].head_count = SOME_FIRST_HEAD;
	elsewhere[STEP_ELSEWHERE_OUTPUT].output_compact = 0;
	elsewhere[STEP_ELSEWHERE_POOL].pool_ratio = 0;
	elsewhere[STEP_ELSEWHERE_SCORES].scores.byte_count = 0;
	for (size_t index = 0; index < COUNT_OF(elsewhere); index++) {
		const uint32_t count = launches_of(&elsewhere[index], plain);
		expect(count != 0 &&
			       step_launches_of(&elsewhere[index], launches) ==
				       count &&
			       memcmp(launches, plain, sizeof(plain)) == 0,
		       "where it does not apply: the launches of every program");
	}
	struct ds41f_attention_core_description refused = base;
	refused.pool_records = 1;
	refused.pool.byte_count = (uint64_t)SESSIONS * RECORDS_POOL_STRIDE;
	expect(launches_of(&refused, plain) == 0u &&
		       step_launches_of(&refused, launches) == 0u,
	       "FP4 records in the fixed order: refused by both");
	refused = base;
	refused.scores.byte_offset++;
	expect(step_launches_of(&refused, launches) == 0u,
	       "scores off their line: refused as the reference order's");
}

static void test_model_launches(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_description description = model_description();
	struct ds41f_attention_core_arguments_record record = {
		STEP_OFFSET,
		QUERIES_OFFSET,
		RING_OFFSET,
		RING_STRIDE,
		POOL_OFFSET,
		POOL_STRIDE,
		SELECTION_OFFSET,
		SINKS_OFFSET,
		ROTATION_OFFSET + THETA_1_OFFSET,
		OUTPUT_OFFSET,
		0,
		CONTEXT_LIMIT,
		SESSIONS,
		DS41F_POOLED_RATIO,
		0,
		DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
		0,
		0,
		0
	};
	const uint32_t threads = DS41F_ATTENTION_CORE_THREADS,
		       value_threads = DS41F_ATTENTION_CORE_VALUE_THREADS;
	context_text = "the model's launches";
	expect(sizeof(record) == DS41F_ATTENTION_CORE_ARGUMENT_BYTES,
	       "the record has its size");
	expect(launches_of(&description, launches) == 1u,
	       "the model's layout is accepted: one launch");
	expect_launch(
		&launches[0], MADE_UP_KERNEL, ROWS, HEAD_BLOCKS, 1u, threads,
		DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE, &record,
		"every head: 8 rows by 8 blocks of heads, the record by hand");
	description.order = LINEAR_ORDER_REFERENCE;
	record.scores_offset = SCORES_OFFSET;
	record.heads_per_block = HEADS;
	expect(launches_of(&description, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "the reference order: two launches");
	expect_launch(
		&launches[0], MADE_UP_SCORES_KERNEL, ROWS, 1u, KEY_TILES,
		threads,
		DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(
			DS41F_ATTENTION_CORE_SCORE_TILES_MOST),
		&record,
		"its scores at 8 rows: every head a block (a key read once a row), the scores' offset");
	record.heads_per_block = DS41F_ATTENTION_CORE_VALUE_TILES_MOST *
				 DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
	expect_launch(
		&launches[1], MADE_UP_VALUES_KERNEL, ROWS,
		HEADS / record.heads_per_block, DIM_TILES, value_threads,
		DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(
			DS41F_ATTENTION_CORE_VALUE_TILES_MOST),
		&record,
		"its values at 8 rows: blocks of 16 heads and tiles of dims, the same record");
	description.row_count = 1;
	description.step.byte_count =
		STEP_BLOCK_BYTES_VALUE + STEP_ROW_BYTES_VALUE;
	record.heads_per_block = DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
	expect(launches_of(&description, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "the reference order at one row");
	expect_launch(&launches[0], MADE_UP_SCORES_KERNEL, 1u, HEAD_BLOCKS,
		      KEY_TILES, threads,
		      DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(1u), &record,
		      "its scores at a row: 8 heads a block");
	expect_launch(&launches[1], MADE_UP_VALUES_KERNEL, 1u, HEAD_BLOCKS,
		      DIM_TILES, value_threads,
		      DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(1u), &record,
		      "its values at a row: 8 heads a block");
#if !defined(LINEAR_CLASS_FORMS)
	description = model_description();
	description.order = LINEAR_ORDER_REFERENCE;
	description.arithmetic_class = ARITHMETIC_CLASS_SM_120;
	record.heads_per_block = DS41F_ATTENTION_CORE_EXACT_SCORE_HEADS;
	expect(launches_of(&description, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "the exact profile on class 120: two launches");
	expect_launch(
		&launches[0], MADE_UP_SCORES_KERNEL, ROWS,
		HEADS / DS41F_ATTENTION_CORE_EXACT_SCORE_HEADS, EXACT_KEY_TILES,
		threads, DS41F_ATTENTION_CORE_EXACT_SCORES_SHARED_BYTES, &record,
		"class 120's scores: its blocks of heads and tiles of keys");
	record.heads_per_block = EXACT_VALUE_HEADS_AT_8_ROWS;
	expect_launch(&launches[1], MADE_UP_VALUES_KERNEL, ROWS,
		      HEADS / EXACT_VALUE_HEADS_AT_8_ROWS, EXACT_DIM_TILES,
		      threads, DS41F_ATTENTION_CORE_EXACT_VALUES_SHARED_BYTES,
		      &record, "class 120's values at 8 rows");
	description.row_count = 1;
	description.step.byte_count =
		STEP_BLOCK_BYTES_VALUE + STEP_ROW_BYTES_VALUE;
	record.heads_per_block = 1;
	expect(launches_of(&description, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "class 120 at one row");
	expect_launch(&launches[1], MADE_UP_VALUES_KERNEL, 1u, HEADS,
		      EXACT_DIM_TILES, threads,
		      DS41F_ATTENTION_CORE_EXACT_VALUES_SHARED_BYTES, &record,
		      "class 120's values at a row: a head a block");
#endif
    description = model_description();
    description.first_head = SOME_FIRST_HEAD;
    description.head_count = SOME_HEAD_COUNT;
    record.first_head = SOME_FIRST_HEAD;
    record.scores_offset = 0;
    record.heads_per_block = DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
    expect(launches_of(&description, launches) == 1u, "heads 24 .. 39 are accepted");
    expect_launch(
	    &launches[0], MADE_UP_KERNEL, ROWS,
	    SOME_HEAD_COUNT / DS41F_ATTENTION_CORE_HEADS_PER_BLOCK, 1u, threads,
	    DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE, &record,
	    "heads 24 .. 39: two blocks of heads, the first head in the record");
    description.order = LINEAR_ORDER_REFERENCE;
    record.scores_offset = SCORES_OFFSET;
    record.heads_per_block = SOME_HEAD_COUNT;
    expect(launches_of(&description, launches) ==
		   DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	   "heads 24 .. 39 in the reference order");
    expect_launch(&launches[0], MADE_UP_SCORES_KERNEL, ROWS, 1u, KEY_TILES,
		  threads,
		  DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(
			  SOME_HEAD_COUNT / DS41F_ATTENTION_CORE_HEADS_PER_BLOCK),
		  &record,
		  "heads 24 .. 39: the most heads that divide them, a block");
    /* output_compact: heads 24 .. 39 into rows of those heads alone (output_row_heads 16), 16 heads' bytes a row */
    description.order = model_description().order;
    description.output_compact = 1;
    description.output.byte_count =
	    (uint64_t)ROWS * SOME_HEAD_COUNT * DS41F_STATE_ROW_BYTES;
    record.scores_offset = 0;
    record.heads_per_block = DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
    record.output_row_heads = SOME_HEAD_COUNT;
    expect(launches_of(&description, launches) == 1u, "heads 24 .. 39 into compact rows are accepted");
    expect_launch(&launches[0], MADE_UP_KERNEL, ROWS,
		  SOME_HEAD_COUNT / DS41F_ATTENTION_CORE_HEADS_PER_BLOCK, 1u, threads,
		  DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE, &record,
		  "compact rows: the head count a row");
    description.output.byte_count -= 1u;
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, "the output", "compact rows one byte short refused");
    description.output.byte_count += 1u;
    description.output_compact = NOT_A_FLAG;
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, "output_compact 2: 0 or 1", "output_compact 2 refused");
    description = model_description();
    description.pool_ratio = 0;
    description.pool = (struct linear_range){ UINT64_MAX, UINT64_MAX };
    description.selection = description.ring;
    description.scores = description.ring;
    record = (struct ds41f_attention_core_arguments_record){
	    STEP_OFFSET,
	    QUERIES_OFFSET,
	    RING_OFFSET,
	    RING_STRIDE,
	    0,
	    0,
	    0,
	    SINKS_OFFSET,
	    ROTATION_OFFSET,
	    OUTPUT_OFFSET,
	    0,
	    CONTEXT_LIMIT,
	    SESSIONS,
	    0,
	    0,
	    DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
	    0,
	    0,
	    0
    };
    expect(launches_of(&description, launches) == 1u,
           "the window alone is accepted whatever its pool, selection and (in the fixed order) scores");
    expect_launch(&launches[0], MADE_UP_KERNEL, ROWS, HEAD_BLOCKS, 1u, threads,
		  DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE, &record,
		  "the window alone: no pool, theta 0");
}

/* ---- the refusals ---- */

static void expect_refused(const struct ds41f_attention_core_description *description,
			   uint64_t arena_byte_count,
			   const struct ds41f_attention_core_kernels *kernels,
			   const char *words, const char *what)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct kernel_launch untouched[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	uint32_t count = UNTOUCHED_WORD;
	char logged[CAPTURE_CAPACITY];
	memset(launches, UNTOUCHED_BYTE, sizeof(launches));
	memset(untouched, UNTOUCHED_BYTE, sizeof(untouched));
	capture_begin();
	expect(ds41f_attention_core_prepare(description, arena_byte_count, kernels,
				      launches, &count) == INVALID,
	       what);
	capture_end(logged, sizeof(logged));
	expect_one_error_line_with(logged, words, what);
	expect(memcmp(launches, untouched, sizeof(launches)) == 0 &&
		       count == UNTOUCHED_WORD,
	       "a refusal leaves the launches and their count untouched");
}

enum member { ROWS_MEMBER, SESSIONS_MEMBER, LIMIT_MEMBER, RATIO_MEMBER, FIRST_HEAD_MEMBER, HEAD_COUNT_MEMBER };

struct member_refusal {
    enum member member;
    uint32_t value;
    const char *words;
};
/* The words: the refused count as the error line states it (each line states every rule). */
static const struct member_refusal member_refusals[] = {
	{ ROWS_MEMBER, 0, ", 0 rows," },
	{ ROWS_MEMBER, LINEAR_WIDE_MOST_ROWS + 1u,
	  ", 1025 rows," }, /* chunk_core */
	{ SESSIONS_MEMBER, 0, " 0 sessions," },
	{ LIMIT_MEMBER, 0, " 0 tokens," },
	{ LIMIT_MEMBER,
	  CONTEXT_LIMIT - DS41F_CONTEXT_GRANULE / DS41F_POOLED_RATIO,
	  " 16376 tokens," },
	{ LIMIT_MEMBER, DS41F_CONTEXT_MOST + DS41F_CONTEXT_GRANULE,
	  " 1048592 tokens," },
	{ RATIO_MEMBER, DS41F_POOLED_RATIO + 1u, "ratio 3," },
	{ FIRST_HEAD_MEMBER,
	  DS41F_ATTENTION_CORE_HEADS_PER_BLOCK / DS41F_POOLED_RATIO,
	  "heads from 4:" },
	{ FIRST_HEAD_MEMBER, HEADS + DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
	  "heads from 72:" },
	{ HEAD_COUNT_MEMBER, 0, " 0 heads from" },
	{ HEAD_COUNT_MEMBER, SOME_HEAD_COUNT - 1u, " 15 heads from" },
	{ HEAD_COUNT_MEMBER, HEADS + DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
	  " 72 heads from" },
};

static void test_member_refusals(void)
{
    context_text = "a count refused";
    for (size_t index = 0; index < COUNT_OF(member_refusals); index++) {
	    struct ds41f_attention_core_description description = model_description();
	    uint32_t *const members[] = { &description.row_count,
					  &description.session_capacity,
					  &description.context_token_limit,
					  &description.pool_ratio,
					  &description.first_head,
					  &description.head_count };
	    *members[member_refusals[index].member] =
		    member_refusals[index].value;
	    expect_refused(&description, ARENA_BYTES, &made_up_kernels,
			   member_refusals[index].words,
			   member_refusals[index].words);
    }
    struct ds41f_attention_core_description description = model_description();
    description.first_head = HEADS - DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
    description.head_count = SOME_HEAD_COUNT;
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, " 16 heads from 56:", "heads past the 64th");
    description = model_description();
    description.order = (enum linear_order_code)ORDER_BEYOND;
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, ": order 2,", "an order beyond the reference's");
}

static void test_range_refusals(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	context_text = "a range refused";
	struct ds41f_attention_core_description tight = model_description();
	tight.order = LINEAR_ORDER_REFERENCE;
	struct ds41f_attention_core_description description = tight;
	struct linear_range *const ranges[] = {
		&description.step,	&description.queries,
		&description.ring,	&description.pool,
		&description.selection, &description.sinks,
		&description.rotation,	&description.output,
		&description.scores
	};
	expect(launches_of(&tight, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "the ranges laid out tight are accepted");
	for (size_t index = 0; index < COUNT_OF(ranges); index++) {
		description = tight;
		ranges[index]->byte_count--;
		expect_refused(&description, ARENA_BYTES, &made_up_kernels,
			       "the launches touch",
			       "one byte less in a range");
	}
    expect_refused(&tight, ARENA_BYTES - 1u, &made_up_kernels, "leaves the arena", "one byte less in the arena");
    description = tight;
    description.ring.byte_offset +=
	    LINEAR_OFFSET_ALIGNMENT_BYTES / DS41F_POOLED_RATIO;
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, "an offset is a multiple of", "a range off its line");
    description = tight;
    description.output = description.queries;
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, "share a byte", "the output on the queries");
    description = tight;
    description.scores.byte_offset = description.output.byte_offset;    /* its size, from the output's first byte */
    expect_refused(&description, ARENA_BYTES, &made_up_kernels, "share a byte", "the scores on the output");
}

static void test_argument_refusals(void)
{
	struct ds41f_attention_core_description description = model_description();
	const struct ds41f_attention_core_kernels no_fixed = {
		BACKEND_NO_KERNEL,
		MADE_UP_SCORES_KERNEL,
		MADE_UP_VALUES_KERNEL,
		MADE_UP_BLOCK_KERNEL,
		MADE_UP_SCORES_RECORDS_KERNEL,
		MADE_UP_VALUES_RECORDS_KERNEL,
		MADE_UP_SOFTMAX_KERNEL,
		MADE_UP_WEIGHTED_VALUES_KERNEL,
		MADE_UP_ROW_SCORES_KERNEL,
		MADE_UP_ROW_VALUES_KERNEL,
		MADE_UP_ROW_JOINED_VALUES_KERNEL,
		MADE_UP_SPAN_SCORES_KERNEL,
		MADE_UP_RANK_SCORES_KERNEL,
		MADE_UP_RANK_VALUES_KERNEL
	};
	const struct ds41f_attention_core_kernels no_reference = {
		MADE_UP_KERNEL,
		MADE_UP_SCORES_KERNEL,
		BACKEND_NO_KERNEL,
		MADE_UP_BLOCK_KERNEL,
		MADE_UP_SCORES_RECORDS_KERNEL,
		MADE_UP_VALUES_RECORDS_KERNEL,
		MADE_UP_SOFTMAX_KERNEL,
		MADE_UP_WEIGHTED_VALUES_KERNEL,
		MADE_UP_ROW_SCORES_KERNEL,
		MADE_UP_ROW_VALUES_KERNEL,
		MADE_UP_ROW_JOINED_VALUES_KERNEL,
		MADE_UP_SPAN_SCORES_KERNEL,
		MADE_UP_RANK_SCORES_KERNEL,
		MADE_UP_RANK_VALUES_KERNEL
	};
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	uint32_t count = 0;
	char logged[CAPTURE_CAPACITY];
	context_text = "an argument refused";
	expect_refused(NULL, ARENA_BYTES, &made_up_kernels,
		       "a missing argument", "no description");
	expect_refused(&description, ARENA_BYTES, NULL, "a missing argument",
		       "no kernels");
	expect_refused(&description, ARENA_BYTES, &no_fixed,
		       DS41F_KERNEL_ATTENTION_CORE " is not prepared",
		       "the fixed order's kernel not prepared");
	expect(ds41f_attention_core_prepare(&description, ARENA_BYTES, &no_reference,
				      launches, &count) == STATUS_OK &&
		       count == 1u && launches[0].kernel == MADE_UP_KERNEL,
	       "the fixed order needs no reference kernel");
	description.order = LINEAR_ORDER_REFERENCE;
	expect_refused(&description, ARENA_BYTES, &no_reference,
		       DS41F_KERNEL_ATTENTION_CORE_VALUES " is not prepared",
		       "a reference order's kernel not prepared");
	expect(ds41f_attention_core_prepare(&description, ARENA_BYTES,
					    &no_fixed, launches,
					    &count) == STATUS_OK &&
		       count == DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES &&
		       launches[0].kernel == MADE_UP_SCORES_KERNEL &&
		       launches[1].kernel == MADE_UP_VALUES_KERNEL,
	       "the reference order needs no fixed kernel");
	description.order = LINEAR_ORDER_FIXED;
	capture_begin();
	expect(ds41f_attention_core_prepare(&description, ARENA_BYTES,
				      &made_up_kernels, NULL,
				      &count) == INVALID &&
		       ds41f_attention_core_prepare(&description, ARENA_BYTES,
					      &made_up_kernels, launches,
					      NULL) == INVALID,
	       "nowhere to put the launches or their count");
	capture_end(logged, sizeof(logged));
	expect(test_log_is_expected(logged, "a missing argument", false),
	       "nowhere to put the launches or their count");
}

/* ---- the block core ---- */

static void test_block(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	context_text = "the block core";
	for (uint32_t rows = 1; rows <= ROWS; rows++) {
		struct ds41f_attention_core_description description =
			model_description();
		description.pool_ratio = 0;
		description.window_mode = DS41F_ATTENTION_CORE_WINDOW_BLOCK;
		description.row_count = rows;
		description.step.byte_count =
			STEP_BLOCK_BYTES_VALUE +
			(uint64_t)rows * STEP_ROW_BYTES_VALUE;
		const struct ds41f_attention_core_arguments_record record = {
			STEP_OFFSET,
			QUERIES_OFFSET,
			RING_OFFSET,
			RING_STRIDE,
			0,
			0,
			0,
			SINKS_OFFSET,
			ROTATION_OFFSET,
			OUTPUT_OFFSET,
			0,
			CONTEXT_LIMIT,
			SESSIONS,
			0,
			0,
			DS41F_ATTENTION_CORE_HEADS_PER_BLOCK,
			0,
			0,
			0
		};
		expect(launches_of(&description, launches) == 1u,
		       "accepted: one launch");
		expect_launch(
			&launches[0], MADE_UP_BLOCK_KERNEL, rows, HEAD_BLOCKS,
			1u, DS41F_ATTENTION_CORE_THREADS,
			DS41F_ATTENTION_CORE_SHARED_BYTES_VALUE, &record,
			"the fixed order's launch of the block kernel: no pool, the rotation's use 0");
	}
	struct ds41f_attention_core_description description = model_description();
	description.window_mode = DS41F_ATTENTION_CORE_WINDOW_BLOCK;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels, "window 1,",
		       "the block with a pool of ratio 2");
	description.pool_ratio = DS41F_DIRECT_RATIO;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels, "window 1,",
		       "the block with a pool of ratio 1");
	description.pool_ratio = 0;
	description.order = LINEAR_ORDER_REFERENCE;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels,
		       "order 1, window 1,",
		       "the block in the reference order");
	description.order = LINEAR_ORDER_FIXED;
	description.window_mode = DS41F_ATTENTION_CORE_WINDOW_BLOCK + 1u;
	expect_refused(&description, ARENA_BYTES, &made_up_kernels, "window 2,",
		       "a window mode beyond the block");
	description.window_mode = DS41F_ATTENTION_CORE_WINDOW_BLOCK;
	struct ds41f_attention_core_kernels no_block = made_up_kernels;
	no_block.attention_core_block = BACKEND_NO_KERNEL;
	expect_refused(&description, ARENA_BYTES, &no_block,
		       DS41F_KERNEL_ATTENTION_CORE_BLOCK " is not prepared",
		       "the block kernel not prepared");
	description.window_mode = DS41F_ATTENTION_CORE_WINDOW_CAUSAL;
	uint32_t count = 0;
	expect(ds41f_attention_core_prepare(&description, ARENA_BYTES, &no_block,
				      launches, &count) == STATUS_OK &&
		       count == 1u && launches[0].kernel == MADE_UP_KERNEL,
	       "the causal window needs no block kernel");
}

/* ---- the kernel's preparation ---- */

/* Every kernel of the core asked of a card of the class by their file, their names and the size of their record. */
static bool
every_kernel_asked(const struct ds41f_attention_core_kernels *kernels,
		   const char *file_name, bool softmax_once)
{
	static const char *const names[] = {
		DS41F_KERNEL_ATTENTION_CORE,
		DS41F_KERNEL_ATTENTION_CORE_SCORES,
		DS41F_KERNEL_ATTENTION_CORE_VALUES,
		DS41F_KERNEL_ATTENTION_CORE_SOFTMAX,
		DS41F_KERNEL_ATTENTION_CORE_WEIGHTED_VALUES,
		DS41F_KERNEL_ATTENTION_CORE_ROW_SCORES,
		DS41F_KERNEL_ATTENTION_CORE_ROW_VALUES,
		DS41F_KERNEL_ATTENTION_CORE_ROW_JOINED_VALUES,
		DS41F_KERNEL_ATTENTION_CORE_SPAN_SCORES,
		DS41F_KERNEL_ATTENTION_CORE_RANK_SCORES,
		DS41F_KERNEL_ATTENTION_CORE_RANK_VALUES
	};
	const uint32_t handles[] = { kernels->attention_core,
				     kernels->attention_core_scores,
				     kernels->attention_core_values,
				     kernels->attention_core_softmax,
				     kernels->attention_core_weighted_values,
				     kernels->attention_core_row_scores,
				     kernels->attention_core_row_values,
				     kernels->attention_core_row_joined_values,
				     kernels->attention_core_span_scores,
				     kernels->attention_core_rank_scores,
				     kernels->attention_core_rank_values };
	const size_t count = softmax_once ? COUNT_OF(handles) :
					    DS41F_ATTENTION_CORE_MOST_LAUNCHES;
	bool asked =
		softmax_once ||
		(kernels->attention_core_softmax == BACKEND_NO_KERNEL &&
		 kernels->attention_core_weighted_values == BACKEND_NO_KERNEL &&
		 kernels->attention_core_row_scores == BACKEND_NO_KERNEL &&
		 kernels->attention_core_row_values == BACKEND_NO_KERNEL &&
		 kernels->attention_core_row_joined_values ==
			 BACKEND_NO_KERNEL &&
		 kernels->attention_core_span_scores == BACKEND_NO_KERNEL &&
		 kernels->attention_core_rank_scores == BACKEND_NO_KERNEL &&
		 kernels->attention_core_rank_values == BACKEND_NO_KERNEL);
	for (size_t first = 0; first < count; first++) {
		for (size_t second = first + 1u; second < count; second++) {
			asked = asked && handles[first] != handles[second];
		}
	}
	for (size_t index = 0; index < count; index++) {
		struct test_host_memory_backend_kernel prepared;
		asked = asked &&
			test_host_memory_backend_kernel_of(0, handles[index],
							   &prepared) &&
			strcmp(prepared.kernel_file_name, file_name) == 0 &&
			strcmp(prepared.function_name, names[index]) == 0 &&
			prepared.argument_byte_count ==
				DS41F_ATTENTION_CORE_ARGUMENT_BYTES;
	}
    return asked;
}

/* A card whose table has room for one kernel more: the first is prepared, the second refused (the backend's line,
 * then the one that names the kernel). The others are not asked. */
static void test_second_kernel_refused(struct ds41f_attention_core_kernels *kernels)
{
	struct device_card *card = NULL;
	char logged[CAPTURE_CAPACITY];
	char name[FILLER_NAME_CAPACITY];
	uint32_t handle = BACKEND_NO_KERNEL;
	bool filled = true;
	test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_80);
	expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
						  &card) == STATUS_OK,
	       "a card opens");
	for (uint32_t kernel = 0;
	     kernel + 1u < BACKEND_MAXIMUM_KERNELS && filled; kernel++) {
		const int length =
			snprintf(name, sizeof(name), "filler_%" PRIu32, kernel);
		filled = length > 0 && (size_t)length < sizeof(name) &&
			 test_host_memory_backend.kernel_prepare(
				 card, DS41F_MODULE_ATTENTION_CORE, name,
				 DS41F_ATTENTION_CORE_ARGUMENT_BYTES,
				 &handle) == STATUS_OK;
	}
    expect(filled, "the card's table is filled to one kernel short");
    capture_begin();
    expect(ds41f_attention_core_kernels_prepare(&test_host_memory_backend, card,
					  CLASS_80,
					  kernels) == STATUS_UNSUPPORTED,
	   "a table with room for the first kernel alone: its status");
    capture_end(logged, sizeof(logged));
    expect(test_log_is_expected(logged, "takes no more", false) &&
		   test_log_is_expected(
			   logged, DS41F_KERNEL_ATTENTION_CORE_SCORES " of ", false),
	   "the second kernel is named");
    expect(kernels->attention_core == UNTOUCHED_WORD && kernels->attention_core_scores == UNTOUCHED_WORD &&
               kernels->attention_core_values == UNTOUCHED_WORD,
           "the second kernel refused leaves every handle untouched");
    test_host_memory_backend.card_close(card, 0);
}

/* The pool's FP4 records (--attention_pool_fp4): the reference order's two launches of the records' kernels, a pool of
 * 288 bytes an entry, the values' blocks DS41F_ATTENTION_CORE_VALUES_RECORDS_BYTES more; refused other than 0 or 1
 * (INVALID), without a pool, in the fixed order and on class 120's emulation (UNSUPPORTED), without their kernels. */
static void test_records(void)
{
	struct kernel_launch launches[DS41F_ATTENTION_CORE_MOST_LAUNCHES];
	struct ds41f_attention_core_description description =
		model_description();
	struct ds41f_attention_core_arguments_record record = {
		STEP_OFFSET,
		QUERIES_OFFSET,
		RING_OFFSET,
		RING_STRIDE,
		POOL_OFFSET,
		RECORDS_POOL_STRIDE,
		SELECTION_OFFSET,
		SINKS_OFFSET,
		ROTATION_OFFSET + THETA_1_OFFSET,
		OUTPUT_OFFSET,
		SCORES_OFFSET,
		CONTEXT_LIMIT,
		SESSIONS,
		DS41F_POOLED_RATIO,
		0,
		HEADS,
		0,
		0,
		0
	};
	char logged[CAPTURE_CAPACITY];
	uint32_t count = 0;
	context_text = "the pool's FP4 records";
	description.order = LINEAR_ORDER_REFERENCE;
	description.pool_records = 1;
	description.pool.byte_count = (uint64_t)SESSIONS * RECORDS_POOL_STRIDE;
	expect(launches_of(&description, launches) ==
		       DS41F_ATTENTION_CORE_REFERENCE_LAUNCHES,
	       "the reference order over records: two launches");
	expect_launch(
		&launches[0], MADE_UP_SCORES_RECORDS_KERNEL, ROWS, 1u,
		KEY_TILES, DS41F_ATTENTION_CORE_THREADS,
		DS41F_ATTENTION_CORE_SCORES_SHARED_BYTES(
			DS41F_ATTENTION_CORE_SCORE_TILES_MOST),
		&record,
		"the records' scores: the FP16 launch's, a pool stride of 288-byte entries");
	record.heads_per_block = DS41F_ATTENTION_CORE_VALUE_TILES_MOST *
				 DS41F_ATTENTION_CORE_HEADS_PER_BLOCK;
	expect_launch(
		&launches[1], MADE_UP_VALUES_RECORDS_KERNEL, ROWS,
		HEADS / record.heads_per_block, DIM_TILES,
		DS41F_ATTENTION_CORE_VALUE_THREADS,
		DS41F_ATTENTION_CORE_VALUES_SHARED_BYTES(
			DS41F_ATTENTION_CORE_VALUE_TILES_MOST) +
			DS41F_ATTENTION_CORE_VALUES_RECORDS_BYTES,
		&record,
		"the records' values: the FP16 launch's, the rings of records' shared memory more");
	struct ds41f_attention_core_description refused = description;
	refused.pool.byte_count -= 1u;
	expect_refused(&refused, ARENA_BYTES, &made_up_kernels, "the pool",
		       "a pool one byte short of its records refused");
	refused = description;
	refused.pool_records = RECORDS_BEYOND;
	expect_refused(
		&refused, ARENA_BYTES, &made_up_kernels,
		"pool_records 2 (ratio 2, order 1, class 0): 0, or 1 on a layer with a pool",
		"pool_records 2 refused");
	struct ds41f_attention_core_kernels unprepared = made_up_kernels;
	unprepared.attention_core_values_records = BACKEND_NO_KERNEL;
	expect_refused(&description, ARENA_BYTES, &unprepared,
		       DS41F_KERNEL_ATTENTION_CORE_VALUES_RECORDS
		       " is not prepared",
		       "records without their values' kernel refused");
	static const struct {
		uint32_t ratio, order, arithmetic_class;
		const char *words;
	} unsupported[] = {
		{ 0, LINEAR_ORDER_REFERENCE, ARITHMETIC_CLASS_SM_80,
		  "pool_records 1 (ratio 0, order 1, class 80)" },
		{ DS41F_POOLED_RATIO, LINEAR_ORDER_FIXED,
		  ARITHMETIC_CLASS_SM_80,
		  "pool_records 1 (ratio 2, order 0, class 80)" },
		{ DS41F_POOLED_RATIO, LINEAR_ORDER_REFERENCE,
		  ARITHMETIC_CLASS_SM_120,
		  "pool_records 1 (ratio 2, order 1, class 120)" },
	};
	for (size_t index = 0; index < COUNT_OF(unsupported); index++) {
		refused = description;
		refused.pool_ratio = unsupported[index].ratio;
		refused.order =
			(enum linear_order_code)unsupported[index].order;
		refused.arithmetic_class = unsupported[index].arithmetic_class;
		count = UNTOUCHED_WORD;
		memset(launches, UNTOUCHED_BYTE, sizeof(launches));
		capture_begin();
		expect(ds41f_attention_core_prepare(
			       &refused, ARENA_BYTES, &made_up_kernels,
			       launches, &count) == STATUS_UNSUPPORTED &&
			       count == UNTOUCHED_WORD,
		       "records without a pool, in the fixed order or on class 120's emulation: unsupported");
		capture_end(logged, sizeof(logged));
		expect_one_error_line_with(logged, unsupported[index].words,
					   "the unsupported records' line");
	}
	/* their kernels: of the class's module, refused on class 120's emulation */
	struct device_card *card = NULL;
	struct ds41f_attention_core_kernels kernels;
	static const uint32_t classes[] = { ARITHMETIC_CLASS_SM_80,
					    ARITHMETIC_CLASS_SM_120_NATIVE };
	for (size_t index = 0; index < COUNT_OF(classes); index++) {
		test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
		test_host_memory_backend_set_arithmetic_class(
			0, ARITHMETIC_CLASS_SM_120);
		expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
							  &card) == STATUS_OK,
		       "a card opens");
		memset(&kernels, UNTOUCHED_BYTE, sizeof(kernels));
		struct test_host_memory_backend_kernel scores, values;
		expect(ds41f_attention_core_records_prepare(
			       &test_host_memory_backend, card, classes[index],
			       &kernels) == STATUS_OK &&
			       test_host_memory_backend_kernel_of(
				       0, kernels.attention_core_scores_records,
				       &scores) &&
			       test_host_memory_backend_kernel_of(
				       0, kernels.attention_core_values_records,
				       &values) &&
			       strcmp(scores.function_name,
				      DS41F_KERNEL_ATTENTION_CORE_SCORES_RECORDS) ==
				       0 &&
			       strcmp(values.function_name,
				      DS41F_KERNEL_ATTENTION_CORE_VALUES_RECORDS) ==
				       0 &&
			       strcmp(scores.kernel_file_name,
				      classes[index] ==
						      ARITHMETIC_CLASS_SM_120_NATIVE ?
					      DS41F_MODULE_ATTENTION_CORE_NATIVE :
					      DS41F_MODULE_ATTENTION_CORE) ==
				       0 &&
			       kernels.attention_core == UNTOUCHED_WORD,
		       "the records' two kernels of the class's module, the others untouched");
		test_host_memory_backend.card_close(card, 0);
	}
	test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
	test_host_memory_backend_set_arithmetic_class(0,
						      ARITHMETIC_CLASS_SM_120);
	expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
						  &card) == STATUS_OK,
	       "a card opens");
	capture_begin();
	expect(ds41f_attention_core_records_prepare(
		       &test_host_memory_backend, card, ARITHMETIC_CLASS_SM_120,
		       &kernels) == STATUS_UNSUPPORTED,
	       "the records' kernels on class 120's emulation: unsupported");
	capture_end(logged, sizeof(logged));
	expect_one_error_line_with(logged, "--pro_emulation=1",
				   "the emulation's refusal names the knob");
	test_host_memory_backend.card_close(card, 0);
}

static void test_kernels_prepare(void)
{
	static const struct backend_operations backend_without_kernels = {
		.name = "no kernels"
	};
	/* the card's class as the backend describes it, and the class the plan prepares it for (120 native on 120) */
	static const uint32_t classes[][ARITHMETIC_CLASS_PAIR] = {
		{ ARITHMETIC_CLASS_SM_80, ARITHMETIC_CLASS_SM_80 },
		{ ARITHMETIC_CLASS_SM_120, ARITHMETIC_CLASS_SM_120 },
		{ ARITHMETIC_CLASS_SM_120, ARITHMETIC_CLASS_SM_120_NATIVE }
	};
	struct ds41f_attention_core_kernels kernels;
	struct device_card *card = NULL;
	char logged[CAPTURE_CAPACITY];
	context_text = "the kernels of a card";
	memset(&kernels, UNTOUCHED_BYTE, sizeof(kernels));
	test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
	expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
						  &card) == STATUS_OK,
	       "a card opens");
	capture_begin();
	expect(ds41f_attention_core_kernels_prepare(NULL, card, CLASS_80, &kernels) ==
			       INVALID &&
		       ds41f_attention_core_kernels_prepare(&backend_without_kernels,
						      card, CLASS_80,
						      &kernels) == INVALID &&
		       ds41f_attention_core_kernels_prepare(&test_host_memory_backend,
						      NULL, CLASS_80,
						      &kernels) == INVALID &&
		       ds41f_attention_core_kernels_prepare(&test_host_memory_backend,
						      card, CLASS_80,
						      NULL) == INVALID,
	       "a missing argument, or a table without kernel_prepare");
	capture_end(logged, sizeof(logged));
	capture_begin();
	expect(ds41f_attention_core_kernels_prepare(&test_host_memory_backend, card,
					      CLASS_80,
					      &kernels) == STATUS_UNSUPPORTED,
	       "a card without a build of the kernels: its status");
	capture_end(logged, sizeof(logged));
	expect_one_error_line_with(logged, DS41F_KERNEL_ATTENTION_CORE " of",
				   "the kernel that fails is named");
	expect(kernels.attention_core == UNTOUCHED_WORD &&
		       kernels.attention_core_scores == UNTOUCHED_WORD &&
		       kernels.attention_core_values == UNTOUCHED_WORD &&
		       kernels.attention_core_block == UNTOUCHED_WORD,
	       "a failure leaves the handles untouched");
	test_host_memory_backend.card_close(card, 0);
	test_second_kernel_refused(&kernels);
	for (size_t index = 0; index < COUNT_OF(classes); index++) {
		test_host_memory_backend_reset(1, CARD_MEMORY_BYTES);
		test_host_memory_backend_set_arithmetic_class(
			0, classes[index][0]);
		expect(test_host_memory_backend.card_open(0, CARD_MEMORY_BYTES,
							  &card) == STATUS_OK,
		       "a card opens");
		const char *const file_name =
			classes[index][1] == ARITHMETIC_CLASS_SM_120_NATIVE ?
				DS41F_MODULE_ATTENTION_CORE_NATIVE :
				DS41F_MODULE_ATTENTION_CORE;
		expect(ds41f_attention_core_kernels_prepare(
			       &test_host_memory_backend, card,
			       classes[index][1], &kernels) == STATUS_OK &&
			       every_kernel_asked(
				       &kernels, file_name,
				       classes[index][1] ==
					       ARITHMETIC_CLASS_SM_80) &&
			       kernels.attention_core_block ==
				       BACKEND_NO_KERNEL,
		       "every kernel is asked of a card of each class by its file (120 native: the native build), "
		       "name and the "
		       "size of its record");
		test_host_memory_backend.card_close(card, 0);
	}
}

int main(void)
{
    error_stream_descriptor = dup(STDERR_FILENO);
    capture_descriptor = mkstemp(capture_path);
    if (error_stream_descriptor < 0 || capture_descriptor < 0) {
        (void)printf("FAILED: the temporary file that stands in for the error stream could not be made\n");
        return EXIT_FAILURE;
    }
    test_exponential_and_rounding();
    test_exact_rows();
    test_weights_apart();
    test_turn_contraction();
    test_model_launches();
    test_softmax_once();
    test_row_blocks();
	test_rank_blocks();
    test_step();
    test_most_heads();
    test_rows_ahead();
    test_member_refusals();
    test_range_refusals();
    test_argument_refusals();
    test_block();
    test_kernels_prepare();
    test_records();
    context_text = "the end of the test";
    expect(close(capture_descriptor) == 0 && unlink(capture_path) == 0 && close(error_stream_descriptor) == 0 &&
               test_host_memory_backend_open_card_count() == 0,
           "the temporary file is removed and no card is left open");
    if (failures != 0) {
        return EXIT_FAILURE;
    }
    (void)printf("attention_core_test passed (%zu counts refused)\n", COUNT_OF(member_refusals));
    return EXIT_SUCCESS;
}
