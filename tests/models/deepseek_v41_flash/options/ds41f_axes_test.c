/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Exercise real CLI parsing and admission without opening a model or a card.
 * Each child starts from pristine cli defaults. */
#include <fcntl.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <linux/magic.h>
#include <errno.h>
#include <stddef.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/wait.h>
#include <unistd.h>
#include "engine/library/block_scaled_linear/expert_relaxed.h"
#include "engine/library/tensor_parallel/peer_row_copy_records.h"
#include "engine/runtime/speculation/draft_policy.h"
#include "engine/runtime/step/step.h"
#include "engine/runtime/step/step_driver.h"
#include "engine/backend/cuda/backend_cuda_kernel_images.h"
#include "support/engram_pack.h"
#include "models/deepseek_v41_flash/support/ds41f_test_pack.h"
#include "common/hooks.h"
#include "engine/runtime/scheduler/serving_cursor.h"
#include "engine/runtime/scheduler/front_end_seam.h"
#include "engine/engram/engram_step.h"
#include "models/deepseek_v41_flash/moe/ds41f_exl3_tc_geometry.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_model.h"
#include "models/deepseek_v41_flash/tensor_parallel/ds41f_tp_stage.h"
#include "engine/cli/cli_state.h"
#include "models/deepseek_v41_flash/plan/ds41f_plan.h"
#include "models/deepseek_v41_flash/options/ds41f_splits.h"
#include "models/deepseek_v41_flash/options/ds41f_options.h"
#include "models/deepseek_v41_flash/options/ds41f_profiles.h"
#include "engine/cli/cli.h"
#include "engine/program/step_records.h"

#define TEST_ARGUMENT_CAPACITY 96u
#define TEST_OPTION_BYTES 96u
#define TEST_LOG_CAPACITY 16384u
#define TEST_OPTION_START 2u
#define TEST_EXTRA_CAPACITY 3u
#define TEST_SPLITS 6u
#define TEST_SPLIT_NAMES \
	"pp5, tp4_pro, tp4_exl3, tp4_a4nx, tp4_fitq, pp5_a4nx" /* the tables, as a refusal names them */
#define TEST_PLACEMENT_BYTES 64u
#define TEST_BATCH_FIRST_STEP_US 19500u
#define TEST_OPTION_ORDERS 2u
#define TEST_REFERENCE_SELECTOR_OPTIONS 2u
#define TEST_REFERENCE_CONTEXT_TOKENS 512u
#define TEST_REFERENCE_VOCABULARY 129280u
#define TEST_REFERENCE_INPUT_CAPACITY 9u
#define TEST_THIN_PIPELINE_STEPS 2u
#define TEST_THIN_WIDE_ROWS 2048u
#define TEST_BATCH_WIDE_ROWS 1024u
#define TEST_BATCH_WINDOW_CORE 2u
#define TEST_BATCH_POOL_DEFERRED_CORE 3u
#define TEST_FULL_DRAFT_DEPTH 5u
#define TEST_OVERRIDE_DRAFT_DEPTH 6u
#define TEST_OVERRIDE_ROUNDS 4u
#define TEST_ORIGINAL_CARD_COUNT 5u
#define TEST_ORIGINAL_CMP_CARDS 4u
#define TEST_ORIGINAL_DECODE_PIPELINE 8u
#define TEST_BANKED_PIPELINE_STEPS 5u
#define TEST_BANKED_SESSION_ACCEPTANCE 6u
/* Stage 2: category=code's draft depth and focus=decode's arm 1 and rows
 * (TP4_PRO) on the Original splits. */
#define TEST_CODE_DRAFT_DEPTH 7u
#define TEST_DECODE_SESSION_ACCEPTANCE 6u
#define TEST_FIX_WORDS 6u /* fix_1dec_cases' most option words */
#define TEST_FIX_WORD_BYTES 128u /* the longest of those words, with room */
#define FITQ2_FOLDER "--fitq2_dir=folder"
#define TEST_FOLDER_SLOTS 2u /* folder_identity_cases: 1 slot against these */
#define TEST_TP_DECODE_ROWS 6u
/* PP5's draft (v0.0.15): block 7 by the rate objective at the live round times, on every row but exact's. */
#define TEST_PP5_DRAFT_BLOCK 7u
#define TEST_PP5_DRAFT_BASE_US 14430u
#define TEST_PP5_DRAFT_TAIL_US 1600u
#define TEST_PP5_DRAFT_ROW_US 1450u
#define TEST_PP5_DRAFT_PROBE_ROUNDS DRAFT_DEFAULT_PROBE_ROUNDS
/* Unbounded sessions: the owner's rule is the raw defaults, 1M context per session on every row an exact recipe does
 * not pin, and on serve the most slots that fit (SESSION_SLOTS_MAX_PARSED at parse, the placement fit at planning); no
 * axis set pins either. Stage 3: PP5_A4NX concurrency=single's rows are 6 (PP5's r7c g3). */
#define TEST_A4NX_SINGLE_ROWS 6u
#define TEST_OWNER_CONTEXT_TOKENS 1048576u
/* TP4_EXL3 concurrency=multiple's BATCH set on serve, as measured at 64K and 8 (TEST_BATCH_AT_EIGHT); it keeps up to
 * STEP_BATCH_MOST_SLOTS open (max: the fit's count up to it). */
#define TEST_BATCH_SESSIONS 8u
/* --session_slots=max parses at a full step's count, so a BATCH serve's slots are 8 whether max or 8 was given */
_Static_assert(TEST_BATCH_SESSIONS == SESSION_SLOTS_MAX_PARSED,
	       "max parses at a full step's sessions");
/* A count above every BATCH set's most (STEP_BATCH_MOST_SLOTS 32) */
#define TEST_ABOVE_BATCH_SLOTS "--session_slots=33"
#define TEST_BATCH_CONTEXT_TOKENS 65536u
#define TEST_BATCH_CONTEXT \
	"--context_tokens=65536" /* the BATCH row as measured */
#define TEST_PIPE_ENDS 2u /* a pipe's two descriptors */
#define TEST_FIT_LINE_MOST \
	11u /* an explicit count's fit line: the most that fit, above the 8 it serves */
#define TEST_SLOTS_OPTION "--session_slots="
#define TEST_DECIMAL_BASE 10 /* a --session_slots count */
#define TEST_PID_WORD \
	"PID" /* a rerun word's stand-in for this process's PID (batch_auto_case) */
#define TEST_AUTO_FLOOR \
	4u /* the rerun word "batch:4": the thin fit's sessions BATCH must hold */
#define TEST_BATCH_SLOTS "--session_slots=8"
/* Stage 3's raw-default switch (nothing inserted), the option that names a split, and the split without it. */
#define TEST_AXES_OFF "--axes=off"
#define TEST_PLACEMENT_PREFIX "--placement="
#define TEST_DEFAULT_SPLIT "pp5"

#define TEST_ORIGINAL_LAYOUT                                                   \
	"vision: card 0; embedding: card 0; layers 0..7: card 0; "             \
	"layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; " \
	"layers 29..39: card 4; head: card 4; draft head: card 4"
/* v0.0.9-beta: PP5's base layout R5 and focus=prefill's Z8 (focus=decode's is L4, TEST_ORIGINAL_LAYOUT) */
#define TEST_R5_LAYOUT                                                             \
	"vision: card 0; embedding: card 0; layers 0..7: card 0; "                 \
	"layers 8..13, 21: card 1; layers 14..20: card 2; layers 22..28: card 3; " \
	"layers 29..39: card 4; head: card 4; draft head: card 4"
#define TEST_Z8_LAYOUT                                                       \
	"vision: card 0; embedding: card 0; layers 0..3, 25..27: card 0; "   \
	"layers 8..9, 20..24: card 1; layers 14..19, 28: card 2; "           \
	"layers 4..7, 10..13: card 3; layers 29..39: card 4; head: card 4; " \
	"draft head: card 4"
/* v0.0.10: PP5's exactness=fast swaps focus=prefill's layout for PR (the pool's FP4 records free the memory it spends);
 * the base keeps R5, focus=decode and the depth-8 recipe L4 */
#define TEST_PR_LAYOUT                                                          \
	"vision: card 0; embedding: card 0; layers 0, 10..13, 27..28: card 0; " \
	"layers 14..16, 23..26: card 1; layers 4, 17..22, 29: card 2; "         \
	"layers 1..3, 30..34: card 3; layers 5..9, 35..39: card 4; "            \
	"head: card 4; draft head: card 4"
#define TEST_FAST_POOL "--attention_pool_fp4=1" /* PP5's fast set */
/* TP4_FITQ's fast set with category=code (v0.0.13), its value, and the explicit 0 that overrides it */
#define TEST_FAST_SUMS "--fitq_decode_integer_sums=5"
#define TEST_FITQ_FAST_SUMS 5u
#define TEST_FITQ_SUMS_ZERO "--fitq_decode_integer_sums=0"
#define TEST_LAYOUT_KEY "--layout="
#define TEST_ROW_SIDES 2u /* a fast row and its balanced row */
#define TEST_LAYOUT_OVERRIDE                                                   \
	"embedding: card 0; vision: card 0; layers 0..7: card 0; "             \
	"layers 8..14: card 1; layers 15..21: card 2; layers 22..28: card 3; " \
	"layers 29..39: card 4; head: card 4; draft head: card 4"

enum test_axis {
	TEST_CATEGORY,
	TEST_EXACTNESS,
	TEST_CONCURRENCY,
	TEST_FOCUS,
	TEST_AXES
};

static const char *const category_values[] = { "code", "prose", "structured",
					       "vision", "balanced" };
static const char *const exactness_values[] = { "exact", "balanced", "fast" };
static const char *const concurrency_values[] = { "single", "multiple",
						  "balanced" };
static const char *const focus_values[] = { "balanced", "ttft", "decode",
					    "prefill" };
static const char *const axis_names[TEST_AXES] = { "category", "exactness",
						   "concurrency", "focus" };
static const char *const split_names[TEST_SPLITS] = { "pp5",	  "tp4_pro",
						      "tp4_exl3", "tp4_a4nx",
						      "tp4_fitq", "pp5_a4nx" };
static unsigned axis_cases_run;

enum test_destination {
	TEST_UNCHANGED,
	TEST_WIDE_ROWS,
	TEST_DRAFT_POLICY,
	TEST_DRAFT_DEPTH,
	TEST_SPECULATIVE_LOOKUP,
	TEST_SPECULATIVE_OFF,
	TEST_DECODE_ROWS,
	TEST_DECODE_ROUNDS,
	TEST_LAYOUT,
	TEST_BATCH_MENU_OFF,
	TEST_HEAD_OFF,
	TEST_TP_METRICS_ON,
	TEST_SESSION_OVERRIDE,
	TEST_BATCH_AT_EIGHT,
	TEST_BATCH_GEOMETRY, /* TEST_BATCH_AT_EIGHT, and the row's whole geometry (ordinary_tuple_geometry) */
	TEST_FITQ_SUMS_FAST, /* TP4_FITQ's code fast value 5 of --fitq_decode_integer_sums */
	TEST_FITQ_SUMS_DEFAULT /* the knob's default 0 */
};

struct axis_test_case {
	const struct axis_choice *choice;
	const char *command;
	const char *extra[TEST_EXTRA_CAPACITY];
	bool extras_first, expand_expected, parse_expected;
	bool placement_expected, batch_expected;
	enum test_destination destination;
	const char *placement; /* NULL: the default GPU split */
};

/* This is the production late-startup verifier gate with host-only program
 * descriptions, on the menu a serve's fit leaves at sessions of them (batch_menu_trim);
 * the parsed menu is kept. In particular, eight-verifier recipes cannot bind a
 * generate's one slot; a serve's fit clamps their walks to its count. Every session, up
 * to a step's most, drafts in one step of such a menu: none takes turns for its draft walks. */
static bool batch_menu_admitted(uint32_t sessions)
{
	uint32_t rows[PROGRAM_BATCH_COSTS], walks[PROGRAM_BATCH_COSTS],
		prices[SERVING_BATCH_COSTS];
	(void)memcpy(rows, batch_rows, sizeof(rows));
	(void)memcpy(walks, batch_verifiers, sizeof(walks));
	(void)memcpy(prices, batch_step_us, sizeof(prices));
	batch_menu_trim(sessions);
	struct execution_program axis_programs[PROGRAM_BATCH_COSTS] = { 0 };
	const struct execution_program *bindings[PROGRAM_BATCH_COSTS] = { 0 };
	uint32_t count = 0;
	for (; count < PROGRAM_BATCH_COSTS && batch_rows[count] != 0; count++) {
		axis_programs[count].kind = PROGRAM_BATCH;
		axis_programs[count].row_count = batch_rows[count];
		axis_programs[count].limits.session_capacity = sessions;
		bindings[count] = &axis_programs[count];
	}
	struct step_driver axis_driver = { .programs = bindings,
					   .program_count = count };
	const result_status status = step_batch_verifiers_attach(
		&axis_driver, batch_verifiers, count);
	const uint32_t together = step_batch_sessions(&axis_driver);
	free(axis_driver.batch_verifiers);
	(void)memcpy(batch_rows, rows, sizeof(rows));
	(void)memcpy(batch_verifiers, walks, sizeof(walks));
	(void)memcpy(batch_step_us, prices, sizeof(prices));
	return status == STATUS_OK &&
	       together == (sessions < STEP_BATCH_MAXIMUM_SESSIONS ?
				    sessions :
				    STEP_BATCH_MAXIMUM_SESSIONS);
}

/* batch_menu_admitted at the parsed session count; where the fit chooses it (max), at every
 * count up to BATCH's most. */
static bool batch_axes_admitted(void)
{
	const uint32_t most = session_slots_max ? STEP_BATCH_MOST_SLOTS :
						  session_slots;
	bool admitted = true;
	for (uint32_t sessions = session_slots_max ? 1u : most;
	     admitted && batch_rows[0] != 0 && sessions <= most; sessions++)
		admitted = batch_menu_admitted(sessions);
	return admitted;
}

static size_t option_name(const char *option, const char **name)
{
	size_t bytes = strcspn(option, "=");
	*name = option;
	if ((bytes == strlen("--draft") &&
	     strncmp(option, "--draft", bytes) == 0) ||
	    (bytes == strlen("--speculative") &&
	     strncmp(option, "--speculative", bytes) == 0)) {
		*name = "--speculative";
		bytes = strlen(*name);
	} else if (bytes == strlen("--speculative_depth") &&
		   strncmp(option, "--speculative_depth", bytes) == 0) {
		*name = "--draft_positions";
		bytes = strlen(*name);
	}
	return bytes;
}

static bool explicitly_selected(const char *setting, int count,
				char *const *arguments)
{
	const char *name;
	const size_t bytes = option_name(setting, &name);
	for (int index = TEST_OPTION_START;
	     index < count &&
	     strncmp(arguments[index], "--", strlen("--")) == 0;
	     index++) {
		const char *candidate;
		if (option_name(arguments[index], &candidate) == bytes &&
		    strncmp(name, candidate, bytes) == 0)
			return true;
	}
	return false;
}

static bool axis_argument(const char *argument)
{
	for (size_t axis = 0; axis < TEST_AXES; axis++) {
		char prefix[TEST_OPTION_BYTES];
		const int written = snprintf(prefix, sizeof(prefix),
					     "--%s=", axis_names[axis]);
		if (written < 0 || (size_t)written >= sizeof(prefix))
			return false;
		if (strncmp(argument, prefix, (size_t)written) == 0)
			return true;
	}
	return false;
}

/* The row whose settings a case inserts: on serve, a row whose set holds a most slot count (TP4_EXL3 BATCH's 32) runs
 * its concurrency=balanced row where the case gives a --session_slots count above it; none, max or a count up to it
 * keep the row. */
static const struct axis_choice *
inserted_choice(const struct axis_test_case *test)
{
	const struct axis_choice *const choice = test->choice;
	if (strcmp(test->command, "serve") != 0 ||
	    choice->serve_slots_most == 0u)
		return choice;
	bool above = false;
	for (size_t index = 0; index < TEST_EXTRA_CAPACITY; index++)
		if (test->extra[index] != NULL &&
		    strncmp(test->extra[index], TEST_SLOTS_OPTION,
			    strlen(TEST_SLOTS_OPTION)) == 0 &&
		    strcmp(test->extra[index] + strlen(TEST_SLOTS_OPTION),
			   "max") != 0)
			above = strtoul(test->extra[index] +
						strlen(TEST_SLOTS_OPTION),
					NULL, TEST_DECIMAL_BASE) >
				choice->serve_slots_most;
	if (!above)
		return choice;
	size_t count = 0;
	const struct axis_choice *const choices = axis_choices_entry(&count);
	for (size_t index = 0; index < count; index++) {
		bool same = strcmp(choices[index].gpu_split,
				   choice->gpu_split) == 0 &&
			    strcmp(choices[index].value[TEST_CONCURRENCY],
				   "balanced") == 0;
		for (size_t axis = 0; same && axis < TEST_AXES; axis++)
			same = axis == TEST_CONCURRENCY ||
			       strcmp(choices[index].value[axis],
				      choice->value[axis]) == 0;
		if (same)
			return &choices[index];
	}
	return NULL;
}

/* The log's "axes set" lines that carry exactly this setting (a clamp note
 * may name the bounding setting again). */
static unsigned set_lines(const char *text, const char *setting)
{
	static const char prefix[] = "axes set ";
	const size_t prefix_bytes = strlen(prefix), bytes = strlen(setting);
	unsigned count = 0;
	for (const char *found = strstr(text, setting); found != NULL;
	     found = strstr(found + bytes, setting))
		if ((size_t)(found - text) >= prefix_bytes &&
		    strncmp(found - prefix_bytes, prefix, prefix_bytes) == 0 &&
		    found[bytes] == '\n')
			count++;
	return count;
}

/* Whether a bound's space-separated key list names the key of bytes bytes */
static bool key_in_list(const char *list, const char *key, size_t bytes)
{
	for (const char *cursor = list; cursor[0] != '\0';) {
		const size_t length = strcspn(cursor, " ");
		if (length == bytes && strncmp(cursor, key, bytes) == 0)
			return true;
		cursor += length + (cursor[length] == ' ' ? 1u : 0u);
	}
	return false;
}

/* A declared setting as composition inserts it: a declared cap whose bounding knob the user gives lowers it to that
 * value less the cap's offset, never below its least (cli_axes.c's bound_value; TP4_FITQ focus=decode's
 * --prefill_decode_rows under an explicit --wide_rows). text holds a lowered setting. */
static const char *capped_setting(const char *setting, int count,
				  char *const *arguments,
				  char text[TEST_OPTION_BYTES])
{
	const size_t key_bytes = strcspn(setting, "=");
	if (setting[key_bytes] != '=')
		return setting;
	const unsigned long set =
		strtoul(setting + key_bytes + 1u, NULL, TEST_DECIMAL_BASE);
	for (size_t index = 0; index < ds41f_axis_profiles.bound_count;
	     index++) {
		const struct axis_bound *const bound =
			&ds41f_axis_profiles.bounds[index];
		if (bound->floor ||
		    !key_in_list(bound->bounded, setting, key_bytes))
			continue;
		const size_t bound_bytes = strlen(bound->bound);
		for (int at = TEST_OPTION_START; at < count; at++) {
			if (strncmp(arguments[at], bound->bound, bound_bytes) !=
				    0 ||
			    arguments[at][bound_bytes] != '=')
				continue;
			const unsigned long value =
				strtoul(arguments[at] + bound_bytes + 1u, NULL,
					TEST_DECIMAL_BASE);
			const unsigned long lowered =
				value >= bound->offset ? value - bound->offset :
							 0u;
			const unsigned long cap =
				lowered > bound->least ? lowered : bound->least;
			const int written = snprintf(text, TEST_OPTION_BYTES,
						     "%.*s=%lu", (int)key_bytes,
						     setting, cap);
			if (set > cap && written > 0 &&
			    written < (int)TEST_OPTION_BYTES)
				return text;
		}
	}
	return setting;
}

/* Compare the table's complete expansion before main's list parser mutates
 * comma-separated arguments. Every inserted setting must also be logged once. */
static bool
declared_settings_match(const struct axis_test_case *test,
			const struct axis_arguments_record *expanded,
			int original_count, char *const *original_arguments)
{
	char *log_text = NULL;
	size_t log_bytes = 0;
	FILE *log = open_memstream(&log_text, &log_bytes);
	if (log == NULL)
		return false;
	axis_log(expanded, log);
	bool passed = fclose(log) == 0;
	const struct axis_choice *const row = inserted_choice(test);
	if (row == NULL) {
		free(log_text);
		return false;
	}
	char split_line[TEST_OPTION_BYTES];
	const int split_written = snprintf(
		split_line, sizeof(split_line),
		"axes gpu_split=%s tuple=%s/%s/%s/%s\n", row->gpu_split,
		row->value[TEST_CATEGORY], row->value[TEST_EXACTNESS],
		row->value[TEST_CONCURRENCY], row->value[TEST_FOCUS]);
	passed = passed && log_text != NULL && split_written > 0 &&
		 (size_t)split_written < sizeof(split_line) &&
		 strstr(log_text, split_line) != NULL;
	for (size_t axis = 0; axis < TEST_AXES; axis++) {
		char selected[TEST_OPTION_BYTES];
		const int written = snprintf(selected, sizeof(selected),
					     "%s=%s", axis_names[axis],
					     expanded->selected[axis] != NULL ?
						     test->choice->value[axis] :
						     "unset");
		passed = passed && written > 0 &&
			 (size_t)written < sizeof(selected) &&
			 strstr(log_text, selected) != NULL;
		if (expanded->selected[axis] != NULL)
			passed = passed &&
				 strcmp(expanded->selected[axis],
					test->choice->value[axis]) == 0;
	}
	const bool serving = strcmp(test->command, "serve") == 0;
	const char *base = !serving && row->generate_settings[0] != '\0' ?
				   row->generate_settings :
				   row->settings;
	char *groups[] = { strdup(base),
			   strdup(serving ? row->serve_settings : "") };
	if (groups[0] == NULL || groups[1] == NULL)
		passed = false;
	unsigned inserted = 0;
	for (size_t group = 0; group < sizeof(groups) / sizeof(groups[0]);
	     group++) {
		char *save = NULL;
		for (char *setting =
			     groups[group] != NULL ?
				     strtok_r(groups[group], "\n", &save) :
				     NULL;
		     setting != NULL; setting = strtok_r(NULL, "\n", &save)) {
			if (explicitly_selected(setting, original_count,
						original_arguments))
				continue;
			const unsigned index = TEST_OPTION_START + inserted;
			char capped_text[TEST_OPTION_BYTES];
			const char *const inserted_setting =
				capped_setting(setting, original_count,
					       original_arguments, capped_text);
			passed = passed && index < (unsigned)expanded->count &&
				 strcmp(expanded->values[index],
					inserted_setting) == 0 &&
				 set_lines(log_text, inserted_setting) == 1u;
			inserted++;
		}
		free(groups[group]);
	}
	unsigned consumed = 0;
	int option_end = TEST_OPTION_START;
	for (; option_end < original_count &&
	       strncmp(original_arguments[option_end], "--", strlen("--")) == 0;
	     option_end++)
		consumed += axis_argument(original_arguments[option_end]) ? 1u :
									    0u;
	passed = passed && expanded->selected_count == consumed &&
		 expanded->inserted_count == inserted &&
		 expanded->count ==
			 original_count - (int)consumed + (int)inserted;
	int remaining = (int)(TEST_OPTION_START + inserted);
	for (int index = TEST_OPTION_START; index < original_count; index++) {
		if (index < option_end &&
		    axis_argument(original_arguments[index]))
			continue;
		passed = passed && remaining < expanded->count &&
			 strcmp(expanded->values[remaining],
				original_arguments[index]) == 0;
		remaining++;
	}
	passed = passed && remaining == expanded->count;
	free(log_text);
	return passed;
}

static bool row_value(const struct axis_choice *choice, enum test_axis axis,
		      const char *value)
{
	return strcmp(choice->value[axis], value) == 0;
}

/* PP5's table, or PP5_A4NX's: PP5's over its hybrid map (2 Dec 2026), its rows PP5's on its own split */
static bool pp5_table(const struct axis_choice *choice)
{
	return strcmp(choice->gpu_split, "pp5") == 0 ||
	       strcmp(choice->gpu_split, "pp5_a4nx") == 0;
}
static enum gpu_split_code pp5_split_of(const struct axis_choice *choice)
{
	return strcmp(choice->gpu_split, "pp5_a4nx") == 0 ? GPU_SPLIT_PP5_A4NX :
							    GPU_SPLIT_PP5;
}

/* Which rows the registry must hold: vision everywhere, exact outside the PP5
 * reference's one session and multiple on the one-slot TP4_PRO split. */
static bool row_held(const struct axis_choice *choice)
{
	const bool exact = row_value(choice, TEST_EXACTNESS, "exact");
	/* exact runs PP5's reference and TP4_EXL3's exact shaping, one session each; TP4_A4NX, TP4_FITQ and PP5_A4NX
	 * have none */
	return row_value(choice, TEST_CATEGORY, "vision") ||
	       (exact && (strcmp(choice->gpu_split, "tp4_pro") == 0 ||
			  strcmp(choice->gpu_split, "tp4_a4nx") == 0 ||
			  strcmp(choice->gpu_split, "tp4_fitq") == 0 ||
			  strcmp(choice->gpu_split, "pp5_a4nx") == 0 ||
			  !row_value(choice, TEST_CONCURRENCY, "single"))) ||
	       (strcmp(choice->gpu_split, "tp4_pro") == 0 &&
		row_value(choice, TEST_CONCURRENCY, "multiple"));
}

/* An Original row on a measured recipe's parsed configuration: PP5 multiple's recipe, or TP4_PRO single and balanced,
 * whose base is original_tp_serial2's (raw-default pins omitted, which raw_default_cases proves parse the same). */
static bool original_recipe_row(const struct axis_choice *choice)
{
	return !row_value(choice, TEST_EXACTNESS, "exact") &&
	       ((pp5_table(choice) &&
		 row_value(choice, TEST_CONCURRENCY, "multiple")) ||
		(strcmp(choice->gpu_split, "tp4_pro") == 0 &&
		 !row_value(choice, TEST_CONCURRENCY, "multiple")));
}

/* v0.0.9-beta's PP5 rows: the base's R5 layout, focus=decode's L4 and focus=prefill's Z8; the depth-8 recipe
 * (concurrency=multiple) keeps its L4 unless focus=prefill gives Z8; the exact reference keeps L4. v0.0.10's fast
 * rows: PR in place of focus=prefill's; the base's R5, focus=decode's and the recipe's L4 kept. PP5_A4NX has no fast
 * set: its fast rows are its balanced rows. */
static const char *pp5_layout(const struct axis_choice *choice)
{
	const bool prefill = row_value(choice, TEST_FOCUS, "prefill");
	const bool fast = strcmp(choice->gpu_split, "pp5") == 0 &&
			  row_value(choice, TEST_EXACTNESS, "fast");
	if (row_value(choice, TEST_EXACTNESS, "exact"))
		return TEST_ORIGINAL_LAYOUT;
	if (prefill)
		return fast ? TEST_PR_LAYOUT : TEST_Z8_LAYOUT;
	if (row_value(choice, TEST_FOCUS, "decode"))
		return TEST_ORIGINAL_LAYOUT;
	if (original_recipe_row(choice))
		return TEST_ORIGINAL_LAYOUT;
	return TEST_R5_LAYOUT;
}

/* A PP5 row's pool: FP4 records on exactness=fast (--attention_pool_fp4), FP16 elsewhere. */
static bool pool_matches(const struct axis_choice *choice)
{
	return ds41f_attention_pool_fp4 ==
	       (strcmp(choice->gpu_split, "pp5") == 0 &&
				row_value(choice, TEST_EXACTNESS, "fast") ?
			1u :
			0u);
}

/* A row's experts' scale codes: in 4 bits on a serve of PP5's concurrency=multiple (v0.0.18), the pack's bytes on every
 * other row, and on generate, which runs one session. */
static bool scale_bits_match(const struct axis_choice *choice, bool serving)
{
	const bool packed = serving && strcmp(choice->gpu_split, "pp5") == 0 &&
			    row_value(choice, TEST_CONCURRENCY, "multiple");
	return ds41f_expert_scale_bits ==
	       (packed ? DS41F_EXPERT_SCALE_NIBBLE_BITS :
			 DS41F_EXPERT_SCALE_BYTE_BITS);
}

/* A row's draft defaults (knob_defaults): on PP5, PP5_FITQ2 and PP4_FITQ2 the embedding's copy in int8 a row,
 * and for serve and generate the heads in 4 bits and, where the cards draft, the target's head screened; on the others
 * bfloat16 and one dense product */
static bool head_defaults_match(const char *command)
{
	const bool by_codes = execution_placement == GPU_SPLIT_PP5 ||
			      execution_placement == GPU_SPLIT_PP5_FITQ2 ||
			      execution_placement == GPU_SPLIT_PP4_FITQ2;
	const uint32_t heads = by_codes && strcmp(command, "load") != 0 ? 1u :
									  0u;
	return ds41f_draft_quantized_embedding == (by_codes ? 1u : 0u) &&
	       ds41f_draft_quantized_head == heads &&
	       ds41f_head_screen ==
		       (speculative >= SPECULATIVE_DEVICE ? heads : 0u);
}

/* --expert_tile_rows where no row gives it (knob_defaults): v0.0.17's limit on a TP split, the lower one, measured on
 * PP5, on the pipeline splits */
static bool tile_rows_match(void)
{
	return ds41f_expert_tile_rows ==
	       (gpu_splits[execution_placement].shape == GPU_SPLIT_TENSOR ?
			DS41F_TP_EXPERT_TILE_ROWS :
			EXPERT_ORDERED_MINIMUM_ROWS);
}

/* The pipeline schedule (step.h) a row parses to: PP5's base the diagonal order and the arrival gate on front steps,
 * focus=prefill the gate on every step, large side copies and retirement by mark; exact and TP4_PRO the raw
 * defaults (0). */
static bool pipeline_schedule_matches(const struct axis_choice *choice)
{
	const bool pp5 = pp5_table(choice) &&
			 !row_value(choice, TEST_EXACTNESS, "exact");
	const bool prefill = pp5 && row_value(choice, TEST_FOCUS, "prefill");
	return pipeline_order == (pp5 ? STEP_PIPELINE_ORDER_DIAGONAL :
					STEP_PIPELINE_ORDER_OLDEST) &&
	       pipeline_arrival == (prefill ? STEP_PIPELINE_ARRIVAL_ALL :
				    pp5	    ? STEP_PIPELINE_ARRIVAL_FRONT :
					      STEP_PIPELINE_ARRIVAL_QUEUED) &&
	       pipeline_retire == (prefill ? STEP_PIPELINE_RETIRE_MARK :
					     STEP_PIPELINE_RETIRE_DRAIN) &&
	       side_copies == (prefill ? STEP_SIDE_COPIES_LARGE :
					 STEP_SIDE_COPIES_OFF);
}

/* Host descriptions model the intended ordinal map, without opening cards.
 * The raw strategy order must put the four CMPs before the native PRO. */
static bool original_card_classes_match(void)
{
	static const uint32_t expected_order[TEST_ORIGINAL_CARD_COUNT] = {
		0u, 1u, 3u, 4u, 2u
	};
	static const uint32_t ordinal_classes[TEST_ORIGINAL_CARD_COUNT] = {
		ARITHMETIC_CLASS_SM_80, ARITHMETIC_CLASS_SM_80,
		ARITHMETIC_CLASS_SM_120_NATIVE, ARITHMETIC_CLASS_SM_80,
		ARITHMETIC_CLASS_SM_80
	};
	if (card_count != TEST_ORIGINAL_CARD_COUNT)
		return false;
	uint32_t used = 0;
	for (uint32_t slot = 0; slot < TEST_ORIGINAL_CARD_COUNT; slot++) {
		const uint32_t ordinal = card_order[slot];
		if (ordinal >= TEST_ORIGINAL_CARD_COUNT ||
		    ordinal != expected_order[slot] ||
		    (used & (1u << ordinal)) != 0)
			return false;
		const uint32_t expected_class =
			slot < TEST_ORIGINAL_CMP_CARDS ?
				ARITHMETIC_CLASS_SM_80 :
				ARITHMETIC_CLASS_SM_120_NATIVE;
		if (ordinal_classes[ordinal] != expected_class)
			return false;
		used |= 1u << ordinal;
	}
	return used == (1u << TEST_ORIGINAL_CARD_COUNT) - 1u;
}

/* The native head qualifier prepares this module on both card classes before
 * readiness. Check the linked table, not just the generated C or loose cubins. */
static bool banked_head_kernels_present(void)
{
	static const char *const architectures[] = { "sm_80", "sm_120a" };
	for (size_t architecture = 0;
	     architecture < sizeof(architectures) / sizeof(architectures[0]);
	     architecture++) {
		bool found = false;
		for (uint32_t image = 0; image < cuda_kernel_image_count;
		     image++) {
			const struct cuda_kernel_image *const module =
				&cuda_kernel_images[image];
			found = found ||
				(module->bytes != NULL &&
				 module->byte_count != 0 &&
				 strcmp(module->kernel_name,
					KERNEL_FILE_HEAD_OFFLOAD) == 0 &&
				 strcmp(module->architecture,
					architectures[architecture]) == 0);
		}
		if (!found)
			return false;
	}
	return true;
}

/* The rows and draft knobs of an Original row: TP4_PRO's focus=decode sets
 * 6 rows (otherwise the route's own; 0: no source sets rows, raw PP5's 1),
 * category=code depth 7, clamped to rows less 1 where a source sets rows,
 * and focus=decode the cost-priced depth with session acceptance 6. Under
 * DSpark an unset depth follows the block. Elsewhere a recipe row keeps its
 * measured fixed depth and a raw row the Original default, the cost-priced
 * depth. PP5_A4NX's base runs its route's draft block (5, 5 positions) with
 * session acceptance 6 (D56, 1 Dec 2026), as focus=decode does; PP5 the
 * base's draft on every row (v0.0.15). */
static bool original_draft_geometry(const struct axis_choice *choice,
				    uint32_t route_rows)
{
	if (strcmp(choice->gpu_split, "pp5") == 0)
		return step_rows[0] == LINEAR_MAXIMUM_ROWS &&
		       draft_block == TEST_PP5_DRAFT_BLOCK &&
		       draft_positions == TEST_PP5_DRAFT_BLOCK &&
		       draft_policy.depth_policy == DRAFT_DEPTH_RATE &&
		       draft_policy.base_us == TEST_PP5_DRAFT_BASE_US &&
		       draft_policy.tail_us == TEST_PP5_DRAFT_TAIL_US &&
		       draft_policy.row_us == TEST_PP5_DRAFT_ROW_US &&
		       draft_policy.probe_rounds ==
			       TEST_PP5_DRAFT_PROBE_ROUNDS &&
		       draft_session_acceptance == 0u;
	const bool decode = row_value(choice, TEST_FOCUS, "decode");
	const bool code = row_value(choice, TEST_CATEGORY, "code");
	const bool pp5_base = pp5_table(choice) && !original_recipe_row(choice);
	const bool tp = strcmp(choice->gpu_split, "tp4_pro") == 0;
	const uint32_t rows = decode && tp ? TEST_TP_DECODE_ROWS : route_rows;
	const bool clamped = code && rows != 0u &&
			     TEST_CODE_DRAFT_DEPTH >= rows;
	const uint32_t block = clamped ? rows - 1u :
			       code    ? TEST_CODE_DRAFT_DEPTH :
					 DS41F_DRAFT_BLOCK;
	return step_rows[0] == (rows != 0u ? rows : 1u) &&
	       draft_block == block &&
	       draft_positions == (code || speculative >= SPECULATIVE_DEVICE ?
					   block :
					   SERVING_DRAFT_MOST) &&
	       draft_policy.depth_policy ==
		       (row_value(choice, TEST_FOCUS, "decode") ||
					!original_recipe_row(choice) ?
				DRAFT_DEPTH_COST :
				DRAFT_DEPTH_FIXED) &&
	       draft_session_acceptance ==
		       (decode || pp5_base ? TEST_DECODE_SESSION_ACCEPTANCE :
					     0u);
}

static bool original_tuple_geometry(const struct axis_choice *choice,
				    const char *command)
{
	const bool serving = strcmp(command, "serve") == 0;
	if (ds41f_original_head_offload == DS41F_HEAD_MODE_BANKED &&
	    strcmp(choice->value[TEST_EXACTNESS], "exact") != 0)
		return execution_placement == pp5_split_of(choice) &&
		       ds41f_original_head_offload == DS41F_HEAD_MODE_BANKED &&
		       pro_emulation == 0u && ds41f_official_reference == 0u &&
		       ds41f_official_hc_rows == 0u &&
		       step_rows[0] == LINEAR_MAXIMUM_ROWS &&
		       wide_rows == TEST_BATCH_WIDE_ROWS &&
		       draft_policy.depth_policy == DRAFT_DEPTH_COST &&
		       draft_policy.base_us == DRAFT_DEFAULT_BASE_US &&
		       draft_policy.tail_us == DRAFT_DEFAULT_TAIL_US &&
		       draft_policy.row_us == DRAFT_DEFAULT_ROW_US &&
		       draft_learned_acceptance == 0 &&
		       draft_session_acceptance ==
			       TEST_BANKED_SESSION_ACCEPTANCE &&
		       batch_plan_ties == 0 && tp_pipeline_overlap == 0 &&
		       ds41f_original_chunk_core == 0 &&
		       ds41f_original_dense_staged == 0 &&
		       ds41f_original_wide_experts == 0 &&
		       ds41f_original_batch == 0 &&
		       (!serving ||
			(prefix_reuse == 1 && prefill_order == 0)) &&
		       speculative == SPECULATIVE_DEVICE && is_draft_given &&
		       draft_positions == TEST_FULL_DRAFT_DEPTH &&
		       pipeline_steps ==
			       (serving ? TEST_BANKED_PIPELINE_STEPS : 1u) &&
		       session_slots ==
			       (serving ? SESSION_SLOTS_MAX_PARSED : 1u) &&
		       layout_text != NULL &&
		       strcmp(layout_text, TEST_ORIGINAL_LAYOUT) == 0 &&
		       original_card_classes_match() &&
		       banked_head_kernels_present();
	if (row_value(choice, TEST_EXACTNESS, "exact"))
		return execution_placement == pp5_split_of(choice) &&
		       numerics == NUMERICS_EXACT &&
		       cmp_order == CMP_ORDER_REFERENCE &&
		       linear_order == LINEAR_ORDER_REFERENCE &&
		       linear_profile == LINEAR_PROFILE_PRECISION &&
		       pro_emulation == 0u && ds41f_official_reference == 1u &&
		       ds41f_official_hc_rows == 1u && step_rows[0] == 1u &&
		       context_tokens == TEST_REFERENCE_CONTEXT_TOKENS &&
		       session_slots == 1u && wide_rows == 0u &&
		       full_steps == 0u && speculative == SPECULATIVE_OFF &&
		       pipeline_steps == 1u && chunks_in_flight == 1u &&
		       step_graphs == 1u && batch_rows[0] == 0u &&
		       batch_verifiers[0] == 0u && ds41f_original_batch == 0u &&
		       ds41f_original_chunk_core == 0u &&
		       ds41f_original_dense_staged == 0u &&
		       ds41f_original_wide_experts == 0u &&
		       tp_pipeline_overlap == 0u && layout_text != NULL &&
		       strcmp(layout_text, TEST_ORIGINAL_LAYOUT) == 0 &&
		       pipeline_schedule_matches(choice) &&
		       original_card_classes_match() && pool_matches(choice) &&
		       scale_bits_match(choice, serving) &&
		       head_defaults_match(command) &&
		       (!serving ||
			(prefix_reuse == 0u && prefill_order == 0u));
	const bool multiple =
		strcmp(choice->value[TEST_CONCURRENCY], "multiple") == 0;
	/* Unbounded sessions: no set pins the context or the slots, so every row has 1M context and every serve
	 * parses --session_slots=max. PP5 single and balanced run the split's base: DSpark at eight
	 * rows (six for PP5_A4NX's single), the R5 layout (L4 under focus=decode, Z8 under focus=prefill), the base's
	 * draft (original_draft_geometry), the CLI's pipeline depth (five flights for a multi-session serve) and the
	 * base's pipeline schedule (pipeline_schedule_matches). */
	if (!original_recipe_row(choice))
		return execution_placement == pp5_split_of(choice) &&
		       numerics == NUMERICS_EXACT &&
		       cmp_order == CMP_ORDER_REFERENCE &&
		       linear_order == LINEAR_ORDER_REFERENCE &&
		       linear_profile == LINEAR_PROFILE_PRECISION &&
		       pro_emulation == 0u && ds41f_tp_wire_bf16 == 0u &&
		       ds41f_official_reference == 0u &&
		       ds41f_official_hc_rows == 0u &&
		       speculative == SPECULATIVE_DEVICE &&
		       original_draft_geometry(
			       choice,
			       row_value(choice, TEST_CONCURRENCY, "single") ?
				       TEST_A4NX_SINGLE_ROWS :
				       LINEAR_MAXIMUM_ROWS) &&
		       wide_rows == TEST_BATCH_WIDE_ROWS && full_steps == 1u &&
		       prefill_cone == 1u && chunks_in_flight == 1u &&
		       step_graphs == 1u && batch_rows[0] == 0u &&
		       batch_verifiers[0] == 0u && batch_step_us[0] == 0u &&
		       pipeline_steps ==
			       (serving ? TEST_BANKED_PIPELINE_STEPS : 1u) &&
		       session_slots ==
			       (serving ? SESSION_SLOTS_MAX_PARSED : 1u) &&
		       session_slots_max == serving &&
		       context_tokens == TEST_OWNER_CONTEXT_TOKENS &&
		       ds41f_tp_head_shards == 0u &&
		       ds41f_tp_draft_shards == 0u &&
		       (!serving ||
			(prefix_reuse == 1u && prefill_order == 0u)) &&
		       layout_text != NULL &&
		       strcmp(layout_text, pp5_layout(choice)) == 0 &&
		       pipeline_schedule_matches(choice) &&
		       original_card_classes_match() && pool_matches(choice) &&
		       scale_bits_match(choice, serving) &&
		       head_defaults_match(command);
	const uint32_t depth = !serving || !multiple ?
				       TEST_THIN_PIPELINE_STEPS :
				       TEST_ORIGINAL_DECODE_PIPELINE;
	bool passed =
		execution_placement ==
			(multiple ? pp5_split_of(choice) : GPU_SPLIT_TP4_PRO) &&
		numerics == NUMERICS_EXACT &&
		cmp_order == CMP_ORDER_REFERENCE &&
		linear_order == LINEAR_ORDER_REFERENCE &&
		linear_profile == LINEAR_PROFILE_PRECISION &&
		pro_emulation == 0u && ds41f_tp_wire_bf16 == 0u &&
		ds41f_official_reference == 0u &&
		ds41f_official_hc_rows == 0u &&
		speculative == SPECULATIVE_DEVICE &&
		original_draft_geometry(choice, LINEAR_MAXIMUM_ROWS) &&
		wide_rows == TEST_BATCH_WIDE_ROWS && full_steps == 1u &&
		prefill_cone == 1u && chunks_in_flight == 1u &&
		step_graphs == 1u && batch_rows[0] == 0u &&
		batch_verifiers[0] == 0u && batch_step_us[0] == 0u &&
		pipeline_steps == depth &&
		session_slots == (serving ? SESSION_SLOTS_MAX_PARSED : 1u) &&
		session_slots_max == serving &&
		context_tokens == TEST_OWNER_CONTEXT_TOKENS &&
		ds41f_tp_head_shards == 0u && ds41f_tp_head_stream == 0u &&
		ds41f_tp_draft_shards == 0u && ds41f_tp_draft_layers == 0u &&
		ds41f_tp_code_wire == 0u && ds41f_tp_attention_owner == 0u &&
		prefill_decode_rows == 0u && prefill_order == 0u &&
		original_card_classes_match() && pool_matches(choice) &&
		scale_bits_match(choice, serving) &&
		head_defaults_match(command);
	/* The recipes' --prefix_reuse=0 pinned their measurement protocol and is
	 * not inserted, so serving keeps the prefix cache. */
	if (serving)
		passed = passed && prefix_reuse == 1u;
	if (multiple)
		passed = passed && layout_text != NULL &&
			 strcmp(layout_text, pp5_layout(choice)) == 0;
	else
		passed = passed && layout_text == NULL;
	return passed && pipeline_schedule_matches(choice);
}

static bool ordinary_tuple_geometry(const struct axis_choice *choice,
				    const char *command)
{
	if (metrics != 0u || !tile_rows_match())
		return false;
	if (strcmp(choice->weight_family, "original") == 0 || pp5_table(choice))
		return original_tuple_geometry(choice, command);
	/* Exact is the exact-shaping set (q4's exact-FP32 arm), none of the THIN base: exact numerics, the reference
	 * order, the FP32 wire, DSpark at eight rows, pipeline depth 1, one session. */
	if (row_value(choice, TEST_EXACTNESS, "exact"))
		return gpu_split_tp4_exl3_engine(execution_placement) &&
		       numerics == NUMERICS_EXACT &&
		       cmp_order == CMP_ORDER_REFERENCE &&
		       ds41f_tp_wire_bf16 == 0u &&
		       speculative == SPECULATIVE_DEVICE &&
		       step_rows[0] == LINEAR_MAXIMUM_ROWS &&
		       pipeline_steps == 1u && session_slots == 1u &&
		       batch_rows[0] == 0u;
	/* Concurrency single and balanced run the THIN base, multiple BATCH (a serve with more than 8 slots runs the
	 * balanced row, so the row here is the one inserted; BATCH at max or up to 8 slots). Every row has 1M context
	 * and every serve parses --session_slots=max as several sessions; at 1M the TP4_EXL3 fit is one session (U0,
	 * ds41f_tp_session_fit_test), which takes --session_slots=1's defaults (single_session_defaults):
	 * the stage-2 single rows' configuration, checked below. */
	const bool multiple = row_value(choice, TEST_CONCURRENCY, "multiple");
	const bool serving = strcmp(command, "serve") == 0;
	const bool max_parsed = session_slots_max &&
				session_slots == SESSION_SLOTS_MAX_PARSED;
	if (serving && !multiple && max_parsed &&
	    single_session_defaults(NULL, NULL) == NULL)
		session_slots = 1u; /* what the fit sets */
	/* Category code fixes the draft prices; otherwise the CLI keeps fixed
	 * prices on one-slot THIN and the rate objective on BATCH. Focus decode
	 * owns layer drafting; BATCH's sharded draft rows raise it to 1. */
	bool passed =
		gpu_split_tp4_exl3_engine(execution_placement) &&
		(serving ? multiple || max_parsed : !max_parsed) &&
		draft_policy.depth_policy ==
			(multiple && !row_value(choice, TEST_CATEGORY, "code") ?
				 DRAFT_DEPTH_RATE :
				 DRAFT_DEPTH_FIXED) &&
		ds41f_tp_draft_layers ==
			(row_value(choice, TEST_FOCUS, "decode") || multiple ?
				 1u :
				 0u);
	/* The recipes' --prefix_reuse=0 pinned their measurement protocol. */
	if (serving)
		passed = passed && prefix_reuse == 1u;
	/* TP4_A4NX's and TP4_FITQ's own decode TC MoE operand: I8X2 (ds41f_options.c knob_defaults); TP4_EXL3's FP16 */
	passed = passed && ds41f_exl3_tc_form ==
				   (execution_placement == GPU_SPLIT_TP4_A4NX ||
						    execution_placement ==
							    GPU_SPLIT_TP4_FITQ ?
					    EXL3_TC_FORM_I8X2 :
					    EXL3_TC_FORM_F16);
	/* its prefill operand the same, TP4_FITQ's alone (0 elsewhere: the saved sessions' salt) */
	passed = passed && ds41f_fitq_prefill_form ==
				   (execution_placement == GPU_SPLIT_TP4_FITQ ?
					    EXL3_TC_FORM_I8X2 :
					    EXL3_TC_FORM_F16);
	/* the experts' rotation by layer: TP4_EXL3's default, TP4_FITQ's word of concurrency=multiple */
	passed = passed &&
		 ds41f_exl3_expert_rotation ==
			 (execution_placement == GPU_SPLIT_TP4_EXL3 ||
					  (execution_placement ==
						   GPU_SPLIT_TP4_FITQ &&
					   multiple) ?
				  DS41F_EXL3_TC_ROTATION_LAYERS :
				  0u);
	/* the compact chunk scratch: TP4_FITQ's alone, the split it was run on cards with */
	passed = passed &&
		 ds41f_tp_compact_scratch ==
			 (execution_placement == GPU_SPLIT_TP4_FITQ ? 1u : 0u);
	/* the exchanges ahead of a chunk's other launches: the two splits it was run on cards with */
	passed = passed && ds41f_tp_exchange_priority ==
				   (execution_placement == GPU_SPLIT_TP4_FITQ ||
						    execution_placement ==
							    GPU_SPLIT_TP4_EXL3 ?
					    1u :
					    0u);
	/* a prompt step's graphs from a launcher a card: the same two (ds41f_splits.c parallel_launch_front) */
	passed = passed && tp_parallel_launch ==
				   (execution_placement == GPU_SPLIT_TP4_FITQ ||
						    execution_placement ==
							    GPU_SPLIT_TP4_EXL3 ?
					    TP_PARALLEL_LAUNCH_FRONT_STEPS :
					    0u);
	/* the thin steps' shared index scans: TP4_FITQ's alone */
	passed = passed &&
		 ds41f_tp_index_share ==
			 (execution_placement == GPU_SPLIT_TP4_FITQ ? 1u : 0u);
	/* a chunk's halves: an expert call a half on TP4_FITQ2, the joint call elsewhere; its n-gram rows ahead */
	passed = passed && ds41f_tp_router_gather_rows ==
				   (execution_placement == GPU_SPLIT_TP4_FITQ2 ?
					    DS41F_TP_SPLIT_MOST_ROWS :
					    DS41F_ROUTER_GATHER_ROWS_DEFAULT);
	passed = passed && engram_ahead == 1u &&
		 ds41f_tp_split_overlap ==
			 (execution_placement == GPU_SPLIT_TP4_FITQ2 ?
				  DS41F_SPLIT_PIPELINE :
				  DS41F_SPLIT_JOINT_DOWN);
	passed = passed && head_defaults_match(command);
	passed = passed && numerics == NUMERICS_RELAXED &&
		 cmp_order == CMP_ORDER_REFERENCE && ds41f_tp_wire_bf16 == 1u &&
		 speculative == SPECULATIVE_DEVICE &&
		 draft_positions == TEST_FULL_DRAFT_DEPTH &&
		 ds41f_tp_head_shards == 1u && ds41f_tp_head_stream == 1u &&
		 ds41f_tp_draft_shards == 1u;
	if (multiple) {
		/* Step prices: prose and structured insert the menu; code's
		 * fixed prices keep none; the balanced category leaves it to
		 * the CLI, which prices a measured BATCH plan (serve) itself. */
		const bool code = row_value(choice, TEST_CATEGORY, "code");
		const bool priced =
			!code && (serving || !row_value(choice, TEST_CATEGORY,
							"balanced"));
		passed = passed &&
			 ds41f_batch_core_once ==
				 TEST_BATCH_POOL_DEFERRED_CORE &&
			 wide_rows == TEST_BATCH_WIDE_ROWS &&
			 pipeline_steps == 1u &&
			 batch_rows[0] == LINEAR_MAXIMUM_ROWS &&
			 batch_step_us[0] ==
				 (priced ? TEST_BATCH_FIRST_STEP_US : 0u) &&
			 session_slots == (serving ? TEST_BATCH_SESSIONS : 1u);
		if (!serving)
			passed = passed && batch_rows[1] == 0u &&
				 batch_verifiers[0] == 1u &&
				 batch_verifiers[1] == 0u;
		/* serve: shortest first with concurrent short tails (1 Dec 2026) */
		passed = passed &&
			 prefill_decode_rows ==
				 (serving ? PREFILL_DECODE_DEFAULT_ROWS : 0u) &&
			 prefill_decode_rounds ==
				 prefill_decode_default_rounds &&
			 prefill_decode_waiters ==
				 prefill_decode_default_waiters &&
			 prefill_order ==
				 (serving ? PREFILL_ORDER_SHORT_ROWS : 0u);
	} else {
		passed = passed && wide_rows == TEST_THIN_WIDE_ROWS &&
			 pipeline_steps == TEST_THIN_PIPELINE_STEPS &&
			 batch_rows[0] == 0u && batch_step_us[0] == 0u &&
			 session_slots == 1u &&
			 context_tokens == TEST_OWNER_CONTEXT_TOKENS &&
			 prefill_decode_rows == 0u;
	}
	return passed;
}

static bool destination_matches(enum test_destination destination)
{
	switch (destination) {
	case TEST_UNCHANGED:
		return true;
	case TEST_WIDE_ROWS:
		return wide_rows == TEST_BATCH_WIDE_ROWS;
	case TEST_DRAFT_POLICY:
		return draft_policy.depth_policy == DRAFT_DEPTH_COST;
	case TEST_DRAFT_DEPTH:
		return draft_positions == TEST_OVERRIDE_DRAFT_DEPTH;
	case TEST_SPECULATIVE_LOOKUP:
		return speculative == SPECULATIVE_LOOKUP;
	case TEST_SPECULATIVE_OFF:
		return speculative == SPECULATIVE_OFF;
	case TEST_DECODE_ROWS:
		return prefill_decode_rows == 0u;
	case TEST_DECODE_ROUNDS:
		return prefill_decode_rounds == TEST_OVERRIDE_ROUNDS;
	case TEST_LAYOUT:
		return layout_text != NULL &&
		       strcmp(layout_text, TEST_LAYOUT_OVERRIDE) == 0;
	case TEST_BATCH_MENU_OFF:
		for (size_t cost = 0;
		     cost < sizeof(batch_step_us) / sizeof(batch_step_us[0]);
		     cost++)
			if (batch_step_us[cost] != 0u)
				return false;
		return true;
	case TEST_HEAD_OFF:
		return ds41f_original_head_offload == 0u;
	case TEST_SESSION_OVERRIDE:
		return draft_session_acceptance ==
		       TEST_BANKED_SESSION_ACCEPTANCE;
	case TEST_BATCH_AT_EIGHT:
	case TEST_BATCH_GEOMETRY:
		return batch_rows[0] == LINEAR_MAXIMUM_ROWS &&
		       pipeline_steps == 1u && !session_slots_max &&
		       session_slots == TEST_BATCH_SESSIONS &&
		       context_tokens == TEST_BATCH_CONTEXT_TOKENS;
	case TEST_FITQ_SUMS_FAST:
		return ds41f_fitq_decode_integer_sums == TEST_FITQ_FAST_SUMS;
	case TEST_FITQ_SUMS_DEFAULT:
		return ds41f_fitq_decode_integer_sums == 0u;
	case TEST_TP_METRICS_ON:
		return metrics == 1u &&
		       execution_placement == GPU_SPLIT_TP4_PRO &&
		       ds41f_original_head_offload == 0u &&
		       pipeline_steps == TEST_THIN_PIPELINE_STEPS;
	}
	return false;
}

static bool parse_tuple_case(const struct axis_test_case *test)
{
	char axis_options[TEST_AXES][TEST_OPTION_BYTES];
	for (size_t axis = 0; axis < TEST_AXES; axis++) {
		const int written = snprintf(axis_options[axis],
					     sizeof(axis_options[axis]),
					     "--%s=%s", axis_names[axis],
					     test->choice->value[axis]);
		if (written < 0 ||
		    (size_t)written >= sizeof(axis_options[axis]))
			return false;
	}
	char program[] = "anemone", generate[] = "generate", serve[] = "serve",
	     load[] = "load", messages[] = "messages", tables[] = "tables",
	     weights[] = "weights", placement[TEST_PLACEMENT_BYTES];
	if (test->placement != NULL) {
		const int written = snprintf(placement, sizeof(placement),
					     "--placement=%s", test->placement);
		if (written < 0 || (size_t)written >= sizeof(placement))
			return false;
	}
	char *arguments[TEST_ARGUMENT_CAPACITY] = {
		program, strcmp(test->command, "serve") == 0 ? serve :
			 strcmp(test->command, "load") == 0  ? load :
							       generate
	};
	char *extras[TEST_EXTRA_CAPACITY] = { 0 };
	for (size_t index = 0; index < TEST_EXTRA_CAPACITY; index++) {
		if (test->extra[index] == NULL)
			continue;
		extras[index] = strdup(test->extra[index]);
		if (extras[index] == NULL) {
			for (size_t previous = 0; previous < index; previous++)
				free(extras[previous]);
			return false;
		}
	}
	int count = TEST_OPTION_START;
	if (test->extras_first)
		for (size_t index = 0; index < TEST_EXTRA_CAPACITY; index++)
			if (extras[index] != NULL)
				arguments[count++] = extras[index];
	/* An explicit placement pins the GPU split; without one, PP5. */
	if (test->placement != NULL)
		arguments[count++] = placement;
	for (size_t axis = 0; axis < TEST_AXES; axis++)
		arguments[count++] = axis_options[axis];
	if (!test->extras_first)
		for (size_t index = 0; index < TEST_EXTRA_CAPACITY; index++)
			if (extras[index] != NULL)
				arguments[count++] = extras[index];
	if (strcmp(test->command, "generate") == 0)
		arguments[count++] = messages;
	if (strcmp(test->command, "load") != 0)
		arguments[count++] = tables;
	arguments[count++] = weights;
	FILE *diagnostic = tmpfile();
	const int saved_error = dup(STDERR_FILENO);
	if (diagnostic == NULL || saved_error < 0 ||
	    dup2(fileno(diagnostic), STDERR_FILENO) != STDERR_FILENO) {
		if (diagnostic != NULL)
			(void)fclose(diagnostic);
		if (saved_error >= 0)
			(void)close(saved_error);
		for (size_t index = 0; index < TEST_EXTRA_CAPACITY; index++)
			free(extras[index]);
		return false;
	}
	struct axis_arguments_record expanded = { 0 };
	const bool expanded_ok = axis_expand(count, arguments, &expanded);
	bool passed = expanded_ok == test->expand_expected;
	const struct axis_choice *const row = inserted_choice(test);
	if (expanded_ok) {
		passed = passed && row != NULL && expanded.choice == row &&
			 expanded.slots_unmet ==
				 (row != test->choice ? test->choice : NULL) &&
			 strcmp(expanded.weight_family,
				test->choice->weight_family) == 0 &&
			 strcmp(expanded.gpu_split, test->choice->gpu_split) ==
				 0 &&
			 declared_settings_match(test, &expanded, count,
						 arguments);
		const bool parsed =
			parse_arguments(expanded.count, expanded.values);
		passed = passed && parsed == test->parse_expected;
		if (parsed) {
			passed = passed &&
				 (startup_placement_status() ==
				  PROGRAM_SUCCEEDED) ==
					 test->placement_expected &&
				 batch_axes_admitted() ==
					 test->batch_expected &&
				 destination_matches(test->destination);
			if (test->extra[0] == NULL ||
			    test->destination == TEST_BATCH_GEOMETRY)
				passed = passed && ordinary_tuple_geometry(
							   row, test->command);
		}
	}
	(void)fflush(stderr);
	passed = (dup2(saved_error, STDERR_FILENO) == STDERR_FILENO) && passed;
	(void)close(saved_error);
	passed = fseek(diagnostic, 0L, SEEK_SET) == 0 && passed;
	clearerr(diagnostic);
	char diagnostic_text[TEST_LOG_CAPACITY];
	const size_t diagnostic_bytes = fread(
		diagnostic_text, 1u, sizeof(diagnostic_text) - 1u, diagnostic);
	diagnostic_text[diagnostic_bytes] = '\0';
	passed = passed && ferror(diagnostic) == 0 && fgetc(diagnostic) == EOF;
	if (!test->expand_expected && test->choice->hold[0] != '\0')
		passed = passed &&
			 strstr(diagnostic_text, test->choice->hold) != NULL;
	if (!passed)
		(void)fputs(diagnostic_text, stderr);
	(void)fclose(diagnostic);
	axis_arguments_free(&expanded);
	passed = passed && expanded.values == NULL &&
		 expanded.storage == NULL && expanded.count == 0 &&
		 expanded.selected_count == 0u && expanded.inserted_count == 0u;
	for (size_t index = 0; index < TEST_EXTRA_CAPACITY; index++)
		free(extras[index]);
	return passed;
}

static bool isolated_tuple_case(const struct axis_test_case *test)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(parse_tuple_case(test) ? 0 : 1);
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(
			stderr,
			"failed axes: %s/%s/%s/%s %s (placement %s) %s %s %s\n",
			test->choice->value[TEST_CATEGORY],
			test->choice->value[TEST_EXACTNESS],
			test->choice->value[TEST_CONCURRENCY],
			test->choice->value[TEST_FOCUS],
			test->choice->gpu_split,
			test->placement != NULL ? test->placement : "default",
			test->command,
			test->extra[0] != NULL ? test->extra[0] : "",
			test->extra[1] != NULL ? test->extra[1] : "");
	return passed;
}

static const struct axis_choice *
find_choice(const struct axis_choice *choices, size_t count,
	    const char *category, const char *exactness,
	    const char *concurrency, const char *focus, const char *split)
{
	for (size_t index = 0; index < count; index++)
		if (strcmp(choices[index].value[TEST_CATEGORY], category) ==
			    0 &&
		    strcmp(choices[index].value[TEST_EXACTNESS], exactness) ==
			    0 &&
		    strcmp(choices[index].value[TEST_CONCURRENCY],
			   concurrency) == 0 &&
		    strcmp(choices[index].value[TEST_FOCUS], focus) == 0 &&
		    strcmp(choices[index].gpu_split, split) == 0)
			return &choices[index];
	return NULL;
}

/* Every row names a tabled GPU split and is the only row of its tuple there. */
static bool rows_unique(const struct axis_choice *choices, size_t count)
{
	bool passed = true;
	for (size_t index = 0; index < count; index++) {
		const struct axis_choice *row = &choices[index];
		bool tabled = false;
		for (size_t split = 0; split < TEST_SPLITS; split++)
			tabled = tabled || strcmp(row->gpu_split,
						  split_names[split]) == 0;
		passed = passed && tabled &&
			 find_choice(choices, count, row->value[TEST_CATEGORY],
				     row->value[TEST_EXACTNESS],
				     row->value[TEST_CONCURRENCY],
				     row->value[TEST_FOCUS],
				     row->gpu_split) == row;
	}
	return passed;
}

/* Stage 3: a case without an axis flag runs in two forms. RAW_AXES_OFF puts --axes=off first: nothing is inserted
 * and the parser sees the raw engine defaults, as these cases expected before stage 3. RAW_NO_AXIS runs the argv as
 * given, which takes its split's all-balanced row; that row's parse is the tuple cases'. */
enum raw_form { RAW_NO_AXIS, RAW_AXES_OFF };

/* The all-balanced row a run without an axis flag takes: its --placement's split, else the default (NULL: no table). */
static const struct axis_choice *no_axis_row(const char *const *options,
					     size_t option_count)
{
	const char *split = TEST_DEFAULT_SPLIT;
	for (size_t index = 0; index < option_count; index++)
		if (strncmp(options[index], TEST_PLACEMENT_PREFIX,
			    strlen(TEST_PLACEMENT_PREFIX)) == 0)
			split = options[index] + strlen(TEST_PLACEMENT_PREFIX);
	size_t rows = 0;
	const struct axis_choice *const all = axis_choices_entry(&rows);
	return find_choice(all, rows, "balanced", "balanced", "balanced",
			   "balanced", split);
}

/* Stage 3, "no axis = balanced everywhere": a run without an axis flag (arguments) expands to the argv the same run
 * gives with the four axes at balanced, bound for bound, on its split's all-balanced row (expected). */
static bool all_balanced_expansion(const struct axis_arguments_record *expanded,
				   int count, char *const *arguments,
				   const struct axis_choice *expected)
{
	char category[] = "--category=balanced",
	     exactness[] = "--exactness=balanced",
	     concurrency[] = "--concurrency=balanced",
	     focus[] = "--focus=balanced";
	char *balanced[TEST_ARGUMENT_CAPACITY] = { arguments[0], arguments[1],
						   category,	 exactness,
						   concurrency,	 focus };
	int balanced_count = TEST_OPTION_START + (int)TEST_AXES;
	if (count + (int)TEST_AXES > (int)TEST_ARGUMENT_CAPACITY)
		return false;
	for (int index = TEST_OPTION_START; index < count; index++)
		balanced[balanced_count++] = arguments[index];
	struct axis_arguments_record selected = { 0 };
	bool passed = axis_expand(balanced_count, balanced, &selected) &&
		      expected != NULL && expanded->choice == expected &&
		      selected.choice == expected &&
		      expanded->selected_count == 0u &&
		      selected.selected_count == TEST_AXES &&
		      expanded->inserted_count == selected.inserted_count &&
		      expanded->count == selected.count;
	for (int index = 0; passed && index < expanded->count; index++)
		passed = strcmp(expanded->values[index],
				selected.values[index]) == 0;
	char split_line[TEST_OPTION_BYTES];
	const int written =
		expected != NULL ?
			snprintf(split_line, sizeof(split_line),
				 "axes gpu_split=%s tuple=balanced/balanced/"
				 "balanced/balanced\n",
				 expected->gpu_split) :
			0;
	char *log_text = NULL;
	size_t log_bytes = 0;
	FILE *log = passed ? open_memstream(&log_text, &log_bytes) : NULL;
	if (log != NULL) {
		axis_log(expanded, log);
		passed = fclose(log) == 0 && log_text != NULL && written > 0 &&
			 (size_t)written < sizeof(split_line) &&
			 strstr(log_text, split_line) != NULL;
	} else {
		passed = false;
	}
	free(log_text);
	axis_arguments_free(&selected);
	return passed;
}

/* --axes=off: the argv less that word, nothing selected, inserted or logged. */
static bool axes_off_untouched(const struct axis_arguments_record *expanded,
			       int count, char *const *arguments)
{
	bool passed = expanded->count == count - 1 &&
		      expanded->choice == NULL &&
		      expanded->explicit_count == count &&
		      expanded->explicit_values == arguments &&
		      expanded->selected_count == 0u &&
		      expanded->inserted_count == 0u;
	for (int index = 0; passed && index < expanded->count; index++)
		passed = expanded->values[index] ==
			 arguments[index < (int)TEST_OPTION_START ? index :
								    index + 1];
	for (size_t axis = 0; axis < TEST_AXES; axis++)
		passed = passed && expanded->selected[axis] == NULL;
	char *log_text = NULL;
	size_t log_bytes = 0;
	FILE *log = open_memstream(&log_text, &log_bytes);
	if (log == NULL) {
		passed = false;
	} else {
		axis_log(expanded, log);
		passed = (fclose(log) == 0) && log_bytes == 0u && passed;
	}
	free(log_text);
	return passed;
}

static bool raw_arguments_case(const char *const *options, size_t option_count,
			       bool expansion_expected, bool parse_expected,
			       bool untouched, enum raw_form form)
{
	char program[] = "anemone", generate[] = "generate",
	     messages[] = "messages", tables[] = "tables",
	     weights[] = "weights", axes_off[] = TEST_AXES_OFF;
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, generate };
	char *copies[TEST_ARGUMENT_CAPACITY] = { 0 };
	int count = TEST_OPTION_START;
	const bool raw = untouched && form == RAW_AXES_OFF;
	if (raw)
		arguments[count++] = axes_off;
	for (size_t index = 0; index < option_count; index++) {
		copies[index] = strdup(options[index]);
		if (copies[index] == NULL) {
			for (size_t previous = 0; previous < index; previous++)
				free(copies[previous]);
			return false;
		}
		arguments[count++] = copies[index];
	}
	arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	const bool expanded_ok = axis_expand(count, arguments, &expanded);
	bool passed = expanded_ok == expansion_expected;
	const struct axis_choice *const balanced =
		untouched && !raw ? no_axis_row(options, option_count) : NULL;
	if (expanded_ok && raw) {
		passed = passed &&
			 axes_off_untouched(&expanded, count, arguments);
	} else if (expanded_ok && balanced != NULL) {
		passed = passed && all_balanced_expansion(&expanded, count,
							  arguments, balanced);
	} else if (expanded_ok && untouched) {
		/* a split without a table keeps its raw defaults */
		passed = passed && expanded.count == count &&
			 expanded.values == arguments &&
			 expanded.storage == NULL && expanded.choice == NULL &&
			 expanded.inserted_count == 0u;
	}
	/* The no-axis form parses as its all-balanced row expects, as the --axes=off form and
	 * a flagged run do (a raw --rows=1 --speculative=0 caps the base's inert draft knobs at their parser least). */
	if (expanded_ok)
		passed = (parse_arguments(expanded.count, expanded.values) ==
			  parse_expected) &&
			 passed;
	axis_arguments_free(&expanded);
	for (size_t index = 0; index < option_count; index++)
		free(copies[index]);
	return passed;
}

static bool isolated_raw_form(const char *const *options, size_t option_count,
			      bool expansion_expected, bool parse_expected,
			      bool untouched, enum raw_form form)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(raw_arguments_case(options, option_count,
					 expansion_expected, parse_expected,
					 untouched, form) ?
			      0 :
			      1);
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(stderr, "failed raw axes case%s: %s\n",
			      !untouched ? "" :
			      form == RAW_AXES_OFF ?
					   " (" TEST_AXES_OFF ")" :
					   " (no axis: all-balanced row)",
			      option_count > 0 ? options[0] : "no axes");
	return passed;
}

/* untouched: the options hold no axis flag, so both forms run (raw_form). */
static bool isolated_raw_case(const char *const *options, size_t option_count,
			      bool expansion_expected, bool parse_expected,
			      bool untouched)
{
	bool passed = isolated_raw_form(options, option_count,
					expansion_expected, parse_expected,
					untouched, RAW_NO_AXIS);
	if (untouched)
		passed = isolated_raw_form(options, option_count,
					   expansion_expected, parse_expected,
					   untouched, RAW_AXES_OFF) &&
			 passed;
	return passed;
}

/* A partial tuple resolves to the row with balanced on each unset axis (and,
 * under exact, the reference recipe's single session): expected is that row.
 * A refusal (expected NULL) prints the given reason. */
static bool partial_row_case(const char *const *options, size_t option_count,
			     const struct axis_choice *expected,
			     const char *refusal)
{
	char program[] = "anemone", generate[] = "generate",
	     messages[] = "messages", tables[] = "tables",
	     weights[] = "weights";
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, generate };
	char *copies[TEST_ARGUMENT_CAPACITY] = { 0 };
	int count = TEST_OPTION_START;
	bool passed = option_count + TEST_EXTRA_CAPACITY + TEST_OPTION_START <=
		      TEST_ARGUMENT_CAPACITY;
	for (size_t index = 0; passed && index < option_count; index++) {
		copies[index] = strdup(options[index]);
		passed = copies[index] != NULL;
		arguments[count++] = copies[index];
	}
	arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	FILE *diagnostic = tmpfile();
	const int saved_error = dup(STDERR_FILENO);
	passed = passed && diagnostic != NULL && saved_error >= 0 &&
		 dup2(fileno(diagnostic), STDERR_FILENO) == STDERR_FILENO;
	struct axis_arguments_record expanded = { 0 };
	const bool expanded_ok = passed &&
				 axis_expand(count, arguments, &expanded);
	passed = passed && expanded_ok == (expected != NULL) &&
		 (expected == NULL || expanded.choice == expected);
	(void)fflush(stderr);
	if (saved_error >= 0) {
		passed = dup2(saved_error, STDERR_FILENO) == STDERR_FILENO &&
			 passed;
		(void)close(saved_error);
	}
	char text[TEST_LOG_CAPACITY] = "";
	if (diagnostic != NULL) {
		passed = fseek(diagnostic, 0L, SEEK_SET) == 0 && passed;
		clearerr(diagnostic);
		const size_t bytes =
			fread(text, 1u, sizeof(text) - 1u, diagnostic);
		text[bytes] = '\0';
		(void)fclose(diagnostic);
	}
	if (refusal != NULL)
		passed = passed && strstr(text, refusal) != NULL;
	axis_arguments_free(&expanded);
	for (size_t index = 0; index < option_count; index++)
		free(copies[index]);
	return passed;
}

static bool isolated_partial_case(const char *const *options,
				  size_t option_count,
				  const struct axis_choice *expected,
				  const char *refusal)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(partial_row_case(options, option_count, expected,
				       refusal) ?
			      0 :
			      1);
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(stderr, "failed partial row case: %s %s\n",
			      options[0], option_count > 1u ? options[1] : "");
	return passed;
}

/* Raw flags exercise the real parser while exact still awaits serving gates. */
static bool reference_raw_recipe_cases(const struct axis_choice *reference)
{
	if (reference == NULL)
		return false;
	/* An empty generate base is the serve base (the table stores it once). */
	char *storage = strdup(reference->generate_settings[0] != '\0' ?
				       reference->generate_settings :
				       reference->settings);
	if (storage == NULL)
		return false;
	const char *options[TEST_ARGUMENT_CAPACITY] = { 0 };
	size_t count = 0;
	char *save = NULL;
	for (char *setting = strtok_r(storage, "\n", &save); setting != NULL;
	     setting = strtok_r(NULL, "\n", &save)) {
		if (count == TEST_ARGUMENT_CAPACITY) {
			free(storage);
			return false;
		}
		options[count++] = setting;
	}
	bool passed = isolated_raw_case(options, count, true, true, true);
	const char *const unsupported[] = {
		"--rows=8",	      "--wide_rows=1024",
		"--full_steps=1",     "--context_tokens=513",
		"--speculative=2",    "--official_hc_rows=0",
		"--pro_emulation=1",  "--linear_order=0",
		"--linear_profile=1", "--placement=tp4_exl3",
		"--pipeline_steps=2"
	};
	for (size_t replacement = 0;
	     replacement < sizeof(unsupported) / sizeof(unsupported[0]);
	     replacement++) {
		const size_t bytes = strcspn(unsupported[replacement], "=");
		bool found = false;
		for (size_t index = 0; index < count && !found; index++) {
			if (strcspn(options[index], "=") != bytes ||
			    strncmp(options[index], unsupported[replacement],
				    bytes) != 0)
				continue;
			const char *previous = options[index];
			options[index] = unsupported[replacement];
			passed = isolated_raw_case(options, count, true, false,
						   true) &&
				 passed;
			options[index] = previous;
			found = true;
		}
		passed = found && passed;
	}
	if (count == TEST_ARGUMENT_CAPACITY) {
		free(storage);
		return false;
	}
	const char *const temperatures[] = { "--temperature=0",
					     "--temperature=-0",
					     "--temperature=0.7" };
	for (size_t index = 0;
	     index < sizeof(temperatures) / sizeof(temperatures[0]); index++) {
		options[count] = temperatures[index];
		/* The CLI's existing number grammar rejects a leading sign. */
		passed = isolated_raw_case(options, count + 1u, true,
					   strcmp(temperatures[index],
						  "--temperature=-0") != 0,
					   true) &&
			 passed;
	}
	free(storage);
	if (!passed)
		(void)fputs("failed exact reference raw recipe cases\n",
			    stderr);
	return passed;
}

/* Fresh CLI state in each child: neither the exact axis nor command may override sampling. */
/* the parsed values of --temperature=0.7, --top_p=0.4, --temperature=2 and --top_p=0.001 */
#define CASE_TEMPERATURE 0.7f
#define CASE_TOP_P 0.4f
#define HOT_TEMPERATURE 2.0f
#define NARROW_TOP_P 0.001f
static bool sampling_parser_cases(void)
{
	static const struct {
		const char *temperature_option, *top_p_option, *seed_option;
		float expected_temperature, expected_top_p;
		uint32_t expected_seed;
	} cases[] = { { NULL, NULL, NULL, 0.0f, 1.0f, 0 },
		      { "--temperature=0", "--top_p=1", "--seed=0", 0.0f, 1.0f,
			0 },
		      { "--temperature=0.7", "--top_p=0.4", "--seed=4294967295",
			CASE_TEMPERATURE, CASE_TOP_P, UINT32_MAX },
		      { "--temperature=2", "--top_p=0.001", "--seed=1",
			HOT_TEMPERATURE, NARROW_TOP_P, 1 } };
	bool passed = true;
	for (uint32_t exact = 0; exact <= 1; exact++) {
		for (uint32_t serve = 0; serve <= 1; serve++) {
			for (size_t index = 0;
			     index < sizeof(cases) / sizeof(cases[0]);
			     index++) {
				axis_cases_run++;
				const pid_t child = fork();
				if (child == 0) {
					char program[] = "anemone",
					     generating[] = "generate",
					     serving[] = "serve";
					char messages[] = "messages",
					     tables[] = "tables",
					     weight_path[] = "weights";
					char reference[] = "--exactness=exact";
					char *arguments[TEST_ARGUMENT_CAPACITY] = {
						program, serve != 0 ? serving :
								      generating
					};
					int arguments_count = TEST_OPTION_START;
					if (exact != 0)
						arguments[arguments_count++] =
							reference;
					if (cases[index].temperature_option !=
					    NULL) {
						arguments[arguments_count++] = strdup(
							cases[index]
								.temperature_option);
						arguments[arguments_count++] = strdup(
							cases[index]
								.top_p_option);
						arguments[arguments_count++] = strdup(
							cases[index]
								.seed_option);
					}
					if (serve == 0)
						arguments[arguments_count++] =
							messages;
					arguments[arguments_count++] = tables;
					arguments[arguments_count++] =
						weight_path;
					struct axis_arguments_record expanded = {
						0
					};
					const bool accepted =
						axis_expand(arguments_count,
							    arguments,
							    &expanded) &&
						parse_arguments(
							expanded.count,
							expanded.values) &&
						temperature ==
							cases[index]
								.expected_temperature &&
						top_p ==
							cases[index]
								.expected_top_p &&
						seed == cases[index]
								.expected_seed &&
						is_seed_given ==
							(cases[index]
								 .seed_option !=
							 NULL);
					axis_arguments_free(&expanded);
					_exit(accepted ? 0 : 1);
				}
				int status = 0;
				const bool accepted =
					child > 0 &&
					waitpid(child, &status, 0) == child &&
					WIFEXITED(status) &&
					WEXITSTATUS(status) == 0;
				if (!accepted)
					(void)fprintf(
						stderr,
						"sampling parser failed: exact=%u serve=%u case=%zu\n",
						exact, serve, index);
				passed = accepted && passed;
			}
		}
	}
	return passed;
}

enum test_selection_boundary {
	TEST_COMMON_PLAN,
	TEST_LATE_WITH_AXES,
	TEST_LATE_WITHOUT_AXES, /* stage 3: the all-balanced row */
	TEST_LATE_AXES_OFF, /* --axes=off: nothing inserted */
	TEST_SELECTION_BOUNDARIES
};

static bool selection_boundary_case(enum test_selection_boundary boundary)
{
	char program[] = "anemone", generate[] = "generate",
	     placement[] = "--placement=tp4_exl3", code[] = "--category=code",
	     prose[] = "--category=prose", exactness[] = "--exactness=balanced",
	     concurrency[] = "--concurrency=single", focus[] = "--focus=decode",
	     messages[] = "messages", tables[] = "tables",
	     weights[] = "weights", late[] = "--category=vision",
	     axes_off[] = TEST_AXES_OFF;
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, generate };
	int count = TEST_OPTION_START;
	const bool without_axes = boundary == TEST_LATE_WITHOUT_AXES ||
				  boundary == TEST_LATE_AXES_OFF;
	if (boundary == TEST_LATE_AXES_OFF)
		arguments[count++] = axes_off;
	if (!without_axes) {
		arguments[count++] = placement;
		arguments[count++] = boundary == TEST_COMMON_PLAN ? prose :
								    code;
		arguments[count++] = exactness;
		arguments[count++] = concurrency;
		if (boundary != TEST_COMMON_PLAN)
			arguments[count++] = focus;
	}
	arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	if (boundary != TEST_COMMON_PLAN)
		arguments[count++] = late;
	struct axis_arguments_record expanded = { 0 };
	bool passed = axis_expand(count, arguments, &expanded);
	/* A flag-shaped pack-copy path after the positionals stays the last positional, never an axis. */
	if (passed && boundary == TEST_LATE_AXES_OFF) {
		passed = axes_off_untouched(&expanded, count, arguments) &&
			 expanded.values[expanded.count - 1] == late;
	} else if (passed && boundary == TEST_LATE_WITHOUT_AXES) {
		passed = all_balanced_expansion(&expanded, count, arguments,
						no_axis_row(NULL, 0u)) &&
			 expanded.values[expanded.count - 1] == late;
	} else if (passed) {
		size_t rows = 0;
		const struct axis_choice *const all = axis_choices_entry(&rows);
		const struct axis_choice *const common =
			find_choice(all, rows, "prose", "balanced", "single",
				    "balanced", "tp4_exl3");
		struct axis_test_case test = { .choice = expanded.choice,
					       .command = "generate" };
		passed = expanded.choice != NULL &&
			 (boundary != TEST_COMMON_PLAN ||
			  expanded.choice == common) &&
			 declared_settings_match(&test, &expanded, count,
						 arguments);
		if (boundary == TEST_COMMON_PLAN) {
			/* Compatible full rows may share a command plan without
			 * assigning a value to the omitted focus axis. */
			passed = passed &&
				 expanded.selected_count == TEST_AXES - 1u &&
				 expanded.selected[TEST_FOCUS] == NULL &&
				 parse_arguments(expanded.count,
						 expanded.values) &&
				 startup_placement_status() ==
					 PROGRAM_SUCCEEDED &&
				 batch_axes_admitted() &&
				 ordinary_tuple_geometry(expanded.choice,
							 "generate");
		} else {
			/* A flag-shaped pack-copy path remains a positional argument;
			 * it neither replaces the earlier category nor disappears. */
			passed = passed &&
				 expanded.selected_count == TEST_AXES &&
				 strcmp(expanded.selected[TEST_CATEGORY],
					"code") == 0 &&
				 expanded.values[expanded.count - 1] == late &&
				 strcmp(expanded.values[expanded.count - 1],
					late) == 0;
		}
	}
	axis_arguments_free(&expanded);
	return passed;
}

static bool isolated_boundary_case(enum test_selection_boundary boundary)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(selection_boundary_case(boundary) ? 0 : 1);
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(stderr, "failed axis selection boundary %u\n",
			      (unsigned)boundary);
	return passed;
}

/* A shorter evidence string can be a prefix of a scoped one. Match complete
 * help lines so printing only the longer, first tuple's caveat cannot pass. */
#define TEST_CLAMP_OPTIONS 8u
#define TEST_CLAMP_LINES 3u
#define TEST_CODE_DECODE_TUPLE                                             \
	"--category=code", "--exactness=balanced", "--concurrency=single", \
		"--focus=decode"
#define TEST_CLAMP_NOTE(knob) \
	" " knob " 7 -> 5 (bounded by --rows=6 from focus=decode)"
#define TEST_USER_CLAMP_NOTE(knob) \
	" " knob " 7 -> 5 (bounded by --rows=6 from the user)"
#define TEST_SINGLE_CLAMP_NOTE(knob) \
	" " knob " 7 -> 5 (bounded by --rows=6 from concurrency=single)"
#define TEST_PP5_DEPTH_LINES \
	"axes set --draft_block=7\naxes set --draft_positions=7\n"
#define TEST_INACTIVE_NOTE " (inactive: no device draft on this route)"
#define TEST_EXL3_TTFT_TUPLE                                                  \
	"--category=prose", "--exactness=balanced", "--concurrency=multiple", \
		"--focus=ttft"
#define TEST_FLOOR_NOTE                                                    \
	" --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from " \
	"concurrency=multiple)"
#define TEST_USER_FLOOR_NOTE \
	" --tp_draft_layers 0 -> 1 (required by --tp_draft_shards=1 from the user)"
#define TEST_HEAD_SHARDS_NOTE \
	" --tp_draft_shards 1 -> 0 (bounded by --tp_head_shards=0 from the user)"
#define TEST_LAYERS_NOTE(from)                                       \
	" --tp_draft_layers 1 -> 0 (bounded by --tp_draft_shards=0 " \
	"from " from ")"
#define TEST_EXL3_MULTIPLE_DECODE_TUPLE                                       \
	"--category=prose", "--exactness=balanced", "--concurrency=multiple", \
		"--focus=decode"

enum test_parse { TEST_PARSES, TEST_REFUSES, TEST_UNPARSED };

/* A declared cross-axis bound on the final values, and the inactive-draft
 * note: the resolver's argv, its axis log and the ordinary parser. */
struct clamp_test {
	const char *options[TEST_CLAMP_OPTIONS];
	enum test_parse parse;
	uint32_t rows, block, positions;
	const char *lines[TEST_CLAMP_LINES], *absent;
	uint32_t layers; /* --tp_draft_layers once parsed */
	/* TP4_EXL3 BATCH: serve gives --session_slots=8, without which the row runs its concurrency=balanced row */
	bool batch_serve;
	const char *serve_last; /* serve's last of lines (NULL: the same) */
};

static bool clamp_case(const struct clamp_test *test, bool serving)
{
	char program[] = "anemone", generate[] = "generate", serve[] = "serve",
	     messages[] = "messages", tables[] = "tables",
	     weights[] = "weights";
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serving ?
								     serve :
								     generate };
	char *copies[TEST_CLAMP_OPTIONS] = { 0 };
	int count = TEST_OPTION_START;
	bool passed = true;
	for (size_t index = 0;
	     index < TEST_CLAMP_OPTIONS && test->options[index] != NULL;
	     index++) {
		copies[index] = strdup(test->options[index]);
		passed = passed && copies[index] != NULL;
		arguments[count++] = copies[index];
	}
	char batch_slots[] = TEST_BATCH_SLOTS;
	if (serving && test->batch_serve)
		arguments[count++] = batch_slots;
	if (!serving)
		arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	passed = passed && axis_expand(count, arguments, &expanded);
	char *log_text = NULL;
	size_t log_bytes = 0;
	FILE *log = passed ? open_memstream(&log_text, &log_bytes) : NULL;
	if (log != NULL) {
		axis_log(&expanded, log);
		passed = fclose(log) == 0 && log_text != NULL;
	} else {
		passed = false;
	}
	for (size_t line = 0; passed && line < TEST_CLAMP_LINES; line++) {
		const char *const expected =
			serving && test->serve_last != NULL &&
					line + 1u == TEST_CLAMP_LINES ?
				test->serve_last :
				test->lines[line];
		passed = expected == NULL || strstr(log_text, expected) != NULL;
	}
	passed = passed && (test->absent == NULL ||
			    strstr(log_text, test->absent) == NULL);
	if (passed && test->parse != TEST_UNPARSED) {
		const bool parsed =
			parse_arguments(expanded.count, expanded.values);
		passed = parsed == (test->parse == TEST_PARSES) &&
			 (!parsed || (step_rows[0] == test->rows &&
				      draft_block == test->block &&
				      draft_positions == test->positions &&
				      ds41f_tp_draft_layers == test->layers));
	}
	free(log_text);
	axis_arguments_free(&expanded);
	for (size_t index = 0; index < TEST_CLAMP_OPTIONS; index++)
		free(copies[index]);
	return passed;
}

static bool clamp_cases(void)
{
	static const struct clamp_test tests[] = {
		/* TP4_PRO code/decode: depth 7 on rows 6 is clamped to 5. */
		{ { "--placement=tp4_pro", TEST_CODE_DECODE_TUPLE },
		  TEST_PARSES,
		  TEST_TP_DECODE_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { "axes from category=code:" TEST_CLAMP_NOTE("--draft_block")
			    TEST_CLAMP_NOTE("--draft_positions") "\n",
		    "axes set --draft_block=5\naxes set --draft_positions=5\n",
		    "axes from focus=decode: --draft_policy "
		    "--draft_session_acceptance --rows\n" },
		  "axes set --draft_block=7",
		  0u,
		  false,
		  NULL },
		/* An explicit depth wins and is validated as usual. */
		{ { "--placement=tp4_pro", TEST_CODE_DECODE_TUPLE,
		    "--draft_positions=4" },
		  TEST_PARSES,
		  TEST_TP_DECODE_ROWS,
		  DS41F_DRAFT_BLOCK,
		  TEST_FULL_DRAFT_DEPTH - 1u,
		  { "axes from category=code:" TEST_CLAMP_NOTE(
			    "--draft_block") "\n",
		    NULL, NULL },
		  "axes set --draft_positions",
		  0u,
		  false,
		  NULL },
		{ { "--placement=tp4_pro", TEST_CODE_DECODE_TUPLE,
		    "--draft_positions=7" },
		  TEST_REFUSES,
		  0u,
		  0u,
		  0u,
		  { NULL, NULL, NULL },
		  "axes set --draft_positions",
		  0u,
		  false,
		  NULL },
		/* Bounds act on the final rows: an explicit --rows=8
		 * lifts the clamp... */
		{ { "--placement=tp4_pro", TEST_CODE_DECODE_TUPLE, "--rows=8" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  TEST_CODE_DRAFT_DEPTH,
		  TEST_CODE_DRAFT_DEPTH,
		  { "axes from category=code: --draft_block --draft_positions\n",
		    "axes set --draft_block=7\naxes set --draft_positions=7\n",
		    "axes from focus=decode: --draft_policy "
		    "--draft_session_acceptance\n" },
		  "bounded by",
		  0u,
		  false,
		  NULL },
		/* ...and an explicit --rows=6 keeps it (no r5c stack), naming
		 * the user. */
		{ { "--placement=tp4_pro", TEST_CODE_DECODE_TUPLE, "--rows=6" },
		  TEST_PARSES,
		  TEST_TP_DECODE_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { "axes from category=code:" TEST_USER_CLAMP_NOTE(
			    "--draft_block")
			    TEST_USER_CLAMP_NOTE("--draft_positions") "\n",
		    "axes set --draft_block=5\naxes set --draft_positions=5\n",
		    "axes from focus=decode: --draft_policy "
		    "--draft_session_acceptance\n" },
		  "from focus=decode)",
		  0u,
		  false,
		  NULL },
		/* On PP5 an explicit --rows bounds the inserted depth too. */
		{ { TEST_CODE_DECODE_TUPLE, "--speculative=2", "--rows=6" },
		  TEST_UNPARSED,
		  0u,
		  0u,
		  0u,
		  { "axes from category=code:" TEST_USER_CLAMP_NOTE(
			    "--draft_block")
			    TEST_USER_CLAMP_NOTE("--draft_positions") "\n",
		    "axes set --draft_block=5\naxes set --draft_positions=5\n",
		    NULL },
		  "inactive",
		  0u,
		  false,
		  NULL },
		/* PP5's base drafts block 7 on 8 rows (v0.0.15), so code's depth 7
		 * meets no clamp; focus=decode gives its L4 layout alone, a serve
		 * the decode lane's hold too. */
		{ { TEST_CODE_DECODE_TUPLE },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  TEST_PP5_DRAFT_BLOCK,
		  TEST_PP5_DRAFT_BLOCK,
		  { "axes from category=code: --draft_block --draft_positions\n",
		    TEST_PP5_DEPTH_LINES,
		    "axes from focus=decode: --layout\n" },
		  "bounded by",
		  0u,
		  false,
		  "axes from focus=decode: --layout --decode_lane_hold\n" },
		/* Stage 3: PP5_A4NX's concurrency=single keeps 6 rows (PP5's r7c
		 * g3), which clamp code's depth 7 to 5. */
		{ { "--placement=pp5_a4nx", TEST_CODE_DECODE_TUPLE },
		  TEST_UNPARSED,
		  0u,
		  0u,
		  0u,
		  { "axes from category=code:" TEST_SINGLE_CLAMP_NOTE(
			    "--draft_block")
			    TEST_SINGLE_CLAMP_NOTE("--draft_positions") "\n",
		    "axes set --draft_block=5\naxes set --draft_positions=5\n",
		    NULL },
		  "inactive",
		  0u,
		  false,
		  NULL },
		/* An explicit --rows=8 repeats PP5's own... */
		{ { TEST_CODE_DECODE_TUPLE, "--speculative=2", "--rows=8" },
		  TEST_UNPARSED,
		  0u,
		  0u,
		  0u,
		  { "axes from category=code: --draft_block --draft_positions\n",
		    NULL, NULL },
		  "inactive",
		  0u,
		  false,
		  NULL },
		/* ...and an explicit --speculative=0 keeps the sets, which then
		 * have no DSpark to act on: each line of draft knobs alone is noted
		 * inactive (focus=decode's line holds a layout, so it is not). */
		{ { TEST_CODE_DECODE_TUPLE, "--speculative=0" },
		  TEST_UNPARSED,
		  0u,
		  0u,
		  0u,
		  { "axes from category=code: --draft_block "
		    "--draft_positions" TEST_INACTIVE_NOTE "\n",
		    TEST_PP5_DEPTH_LINES,
		    "axes from focus=decode: --layout\n" },
		  "from the user",
		  0u,
		  false,
		  "axes from focus=decode: --layout --decode_lane_hold\n" },
		/* An explicit --draft_block below category=code's 7 takes its
		 * inserted --draft_positions=7 down to it: an inserted word is
		 * never the user's, and the dependent depth yields to the user's
		 * block (on default rows and with focus=decode alike; PP5's base
		 * inserts depth 7 too, v0.0.15)... */
		{ { "--category=code", "--draft_block=5" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { NULL, NULL, NULL },
		  NULL,
		  0u,
		  false,
		  NULL },
		{ { "--category=code", "--draft_block=6" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK + 1u,
		  DS41F_DRAFT_BLOCK + 1u,
		  { NULL, NULL, NULL },
		  NULL,
		  0u,
		  false,
		  NULL },
		{ { "--category=code", "--focus=decode", "--draft_block=5" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { NULL, NULL, NULL },
		  NULL,
		  0u,
		  false,
		  NULL },
		/* ...while a depth the user gives above it is refused. */
		{ { "--draft_block=5", "--draft_positions=6" },
		  TEST_REFUSES,
		  0u,
		  0u,
		  0u,
		  { NULL, NULL, NULL },
		  NULL,
		  0u,
		  false,
		  NULL },
		/* TP4_EXL3 BATCH: sharded draft rows keep their draft layers, so
		 * a focus without layer drafting is raised to 1. */
		{ { "--placement=tp4_exl3", TEST_EXL3_TTFT_TUPLE },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { TEST_FLOOR_NOTE, "axes set --tp_draft_layers=1\n", NULL },
		  "axes from focus=",
		  1u,
		  true,
		  NULL },
		/* An explicit --tp_draft_layers wins (the engine then refuses
		 * the sharded BATCH plan at startup, as usual). */
		{ { "--placement=tp4_exl3", TEST_EXL3_TTFT_TUPLE,
		    "--tp_draft_layers=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { NULL, NULL, NULL },
		  "required by",
		  0u,
		  true,
		  NULL },
		/* Bounds act on the final values: an explicit
		 * --tp_draft_shards=0 removes the raise... */
		{ { "--placement=tp4_exl3", TEST_EXL3_TTFT_TUPLE,
		    "--tp_draft_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { "axes set --tp_draft_layers=0\n", NULL, NULL },
		  "required by",
		  0u,
		  true,
		  NULL },
		/* ...and an explicit --tp_draft_shards=1 keeps it, naming the
		 * user (on a development build of 8 Nov 2026 the same command started with layers 1). */
		{ { "--placement=tp4_exl3", TEST_EXL3_TTFT_TUPLE,
		    "--tp_draft_shards=1" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { "axes set --tp_draft_layers=1\n", TEST_USER_FLOOR_NOTE,
		    NULL },
		  "from concurrency=multiple)",
		  1u,
		  true,
		  NULL },
		/* An explicit --batch_draft_rows=0 leaves no sharded draft
		 * rows, so no raise. */
		{ { "--placement=tp4_exl3", TEST_EXL3_TTFT_TUPLE,
		    "--batch_draft_rows=0" },
		  TEST_UNPARSED,
		  0u,
		  0u,
		  0u,
		  { "axes set --tp_draft_layers=0\n", NULL, NULL },
		  "required by",
		  0u,
		  true,
		  NULL },
		/* TP4_EXL3's base inserts head and draft shards 1: an explicit
		 * --tp_head_shards=0 lowers the inserted draft shards to 0, so it
		 * parses without a second word... */
		{ { "--placement=tp4_exl3", "--tp_head_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { TEST_HEAD_SHARDS_NOTE, "axes set --tp_draft_shards=0\n",
		    NULL },
		  "required by",
		  0u,
		  false,
		  NULL },
		/* ...and the draft layers focus=decode inserts follow the draft
		 * shards the cap lowered (a bound reads its bounding knob after
		 * that knob's own bounds)... */
		{ { "--placement=tp4_exl3", TEST_CODE_DECODE_TUPLE,
		    "--tp_head_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { TEST_HEAD_SHARDS_NOTE, TEST_LAYERS_NOTE("the axes"),
		    "axes set --tp_draft_layers=0\n" },
		  "required by",
		  0u,
		  false,
		  NULL },
		/* ...on BATCH too, whose floor no longer raises the layers once
		 * the draft shards are 0... */
		{ { "--placement=tp4_exl3", TEST_EXL3_TTFT_TUPLE,
		    "--tp_head_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { TEST_HEAD_SHARDS_NOTE, "axes set --tp_draft_layers=0\n",
		    NULL },
		  "required by",
		  0u,
		  true,
		  NULL },
		{ { "--placement=tp4_exl3", TEST_EXL3_MULTIPLE_DECODE_TUPLE,
		    "--tp_head_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { TEST_HEAD_SHARDS_NOTE, TEST_LAYERS_NOTE("the axes"),
		    "axes set --tp_draft_layers=0\n" },
		  "required by",
		  0u,
		  true,
		  NULL },
		/* ...and an explicit --tp_draft_shards=0 lowers focus=decode's
		 * layers, naming the user. */
		{ { "--placement=tp4_exl3", TEST_CODE_DECODE_TUPLE,
		    "--tp_draft_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { TEST_LAYERS_NOTE("the user"),
		    "axes set --tp_draft_layers=0\n", NULL },
		  "--tp_draft_shards 1 -> 0",
		  0u,
		  false,
		  NULL },
		/* The form that needed both words parses as before, nothing
		 * bounded; an explicit --tp_draft_shards=1 is never altered and
		 * is refused without the head shards. */
		{ { "--placement=tp4_exl3", "--tp_head_shards=0",
		    "--tp_draft_shards=0" },
		  TEST_PARSES,
		  LINEAR_MAXIMUM_ROWS,
		  DS41F_DRAFT_BLOCK,
		  DS41F_DRAFT_BLOCK,
		  { "axes from base=tp4_exl3:", NULL, NULL },
		  "bounded by",
		  0u,
		  false,
		  NULL },
		{ { "--placement=tp4_exl3", "--tp_head_shards=0",
		    "--tp_draft_shards=1" },
		  TEST_REFUSES,
		  0u,
		  0u,
		  0u,
		  { NULL, NULL, NULL },
		  "bounded by",
		  0u,
		  false,
		  NULL }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(tests) / sizeof(tests[0]);
	     index++)
		for (unsigned serving = 0; serving < TEST_OPTION_ORDERS;
		     serving++) {
			axis_cases_run++;
			const pid_t child = fork();
			if (child == 0)
				_exit(clamp_case(&tests[index], serving != 0) ?
					      0 :
					      1);
			int status = 0;
			const bool accepted =
				child > 0 &&
				waitpid(child, &status, 0) == child &&
				WIFEXITED(status) && WEXITSTATUS(status) == 0;
			if (!accepted)
				(void)fprintf(
					stderr, "failed clamp case %zu (%s)\n",
					index,
					serving != 0 ? "serve" : "generate");
			passed = accepted && passed;
		}
	return passed;
}

static bool scoped_help_case(const struct axis_choice *choices, size_t count)
{
	axis_cases_run++;
	char *text = NULL;
	size_t bytes = 0;
	FILE *stream = open_memstream(&text, &bytes);
	if (stream == NULL)
		return false;
	bool passed = help_axes(stream) == 0;
	passed = fclose(stream) == 0 && passed;
	if (text == NULL || bytes == 0u) {
		free(text);
		return false;
	}
	const char *const category_meaning =
		"--category=code|prose|structured|vision|balanced\n"
		"    Workload kind; balanced is beneficial across the applicable measured workloads. "
		"Scope and missing mixed-user gates remain explicit per strategy.\n";
	const char *const concurrency_meaning =
		"--concurrency=single|multiple|balanced\n"
		"    C1 workload, separately qualified C2-C8 workloads, or a measured compromise across both; "
		"this selector is not session_slots or a numeric batch size.\n";
	passed =
		passed && bytes > 0u &&
		strstr(text, category_meaning) != NULL &&
		strstr(text, concurrency_meaning) != NULL &&
		strstr(text, "--exactness=") != NULL &&
		strstr(text, "--focus=") != NULL &&
		strstr(text, "--profile=") == NULL &&
		strstr(text,
		       "\npp5_fitq2, on the rows of pp5_a4nx:\n"
		       "  --decode_lane=2 (serve only), focus=prefill\n") !=
			NULL &&
		strstr(text,
		       "  --pipeline_steps=5 (serve only), concurrency=multiple\n") !=
			NULL &&
		strstr(text,
		       "\npp4_fitq2, on the rows of pp5_a4nx:\n"
		       "  no --card_order and no --layout: its four cards and its cuts are its own\n"
		       "  --decode_lane=2 (serve only), focus=prefill\n") !=
			NULL &&
		strstr(text,
		       "\ntp4_fitq2, on the rows of tp4_fitq:\n"
		       "  --tp_sum_card=N or exactness=fast gives --wide_rows=4096\n"
		       "  exactness=fast gives --prefill_fast_math=49 (61 with --tp_sum_card=N)"
		       " and --prefill_join_tail=3\n"
		       "  fewer rows omit bit 32 and the join\n"
		       "  on the 3.25 bpw map, fast serve fits 4096 then 2048 rows to keep sessions\n"
		       "  a tie at one at 2048 rows takes BATCH unless --concurrency is given\n"
		       "  --exl3_expert_rotation=4 in place of "
		       "--exl3_expert_rotation=3\n") != NULL;
	size_t distinct = 0;
	for (size_t index = 0; index < count; index++) {
		bool repeated = false;
		for (size_t prior = 0; !repeated && prior < index; prior++)
			repeated = strcmp(choices[index].evidence,
					  choices[prior].evidence) == 0;
		if (repeated)
			continue;
		distinct++;
		const size_t capacity = strlen(choices[index].evidence) +
					sizeof("  evidence: \n");
		char *expected = malloc(capacity);
		if (expected == NULL) {
			passed = false;
			break;
		}
		const int written = snprintf(expected, capacity,
					     "  evidence: %s\n",
					     choices[index].evidence);
		const bool present = written >= 0 &&
				     (size_t)written < capacity &&
				     strstr(text, expected) != NULL;
		if (!present)
			(void)fprintf(
				stderr,
				"help omitted scoped evidence for %s/%s/%s/%s (%s)\n",
				choices[index].value[TEST_CATEGORY],
				choices[index].value[TEST_EXACTNESS],
				choices[index].value[TEST_CONCURRENCY],
				choices[index].value[TEST_FOCUS],
				choices[index].gpu_split);
		passed = present && passed;
		free(expected);
	}
	passed = distinct > 1u && passed;
	free(text);
	static const char *const keys[] = { "engram_step_io", "fitq2_dense",
					    "fitq2_tables" };
	for (size_t index = 0; index < sizeof(keys) / sizeof(keys[0]);
	     index++) {
		text = NULL;
		stream = open_memstream(&text, &bytes);
		if (stream == NULL)
			return false;
		const int status = help_knobs(keys[index], stream);
		passed = fclose(stream) == 0 && status == 0 && text != NULL &&
			 strstr(text, index == 0 ? "PP5_FITQ2, PP4_FITQ2" :
						   "pp4_fitq2 and pp5_fitq2") !=
				 NULL &&
			 passed;
		free(text);
	}
	return passed;
}

static bool prompt_token_ids_cases(void)
{
	static const uint32_t expected[] = { 0u,   128803u, 19417u, 566u,
					     345u, 11592u,  17437u, 16u };
	const char valid[] = "[0,128803,19417,566,345,11592,17437,16]";
	uint32_t tokens[TEST_REFERENCE_INPUT_CAPACITY] = { 0 };
	uint32_t count = UINT32_MAX;
	bool passed = prompt_token_ids_parse(valid, strlen(valid),
					     TEST_REFERENCE_VOCABULARY, tokens,
					     TEST_REFERENCE_INPUT_CAPACITY,
					     &count) == STATUS_OK &&
		      count == sizeof(expected) / sizeof(expected[0]) &&
		      memcmp(tokens, expected, sizeof(expected)) == 0;
	const char *const invalid[] = {
		"",	   "[]",       "{}",	       "null",
		"[false]", "[null]",   "[[0]]",	       "[\"0\"]",
		"[-1]",	   "[-0]",     "[0.0]",	       "[1e0]",
		"[NaN]",   "[129280]", "[4294967295]", "[4294967296]",
		"[0,]",	   "[0] [1]"
	};
	for (size_t index = 0; index < sizeof(invalid) / sizeof(invalid[0]);
	     index++) {
		count = UINT32_MAX;
		passed = prompt_token_ids_parse(invalid[index],
						strlen(invalid[index]),
						TEST_REFERENCE_VOCABULARY,
						tokens,
						TEST_REFERENCE_INPUT_CAPACITY,
						&count) != STATUS_OK &&
			 count == UINT32_MAX && passed;
	}
	count = UINT32_MAX;
	passed = prompt_token_ids_parse(valid, strlen(valid),
					TEST_REFERENCE_VOCABULARY, tokens,
					TEST_REFERENCE_INPUT_CAPACITY - 1u,
					&count) == STATUS_UNSUPPORTED &&
		 count == UINT32_MAX && passed;
	passed = prompt_token_ids_parse(valid, strlen(valid),
					TEST_REFERENCE_VOCABULARY, tokens, 1u,
					&count) == STATUS_INVALID_ARGUMENT &&
		 passed;
	passed = prompt_token_ids_parse(valid, strlen(valid),
					TEST_REFERENCE_VOCABULARY, NULL,
					TEST_REFERENCE_INPUT_CAPACITY,
					&count) == STATUS_INVALID_ARGUMENT &&
		 passed;
	return passed;
}

enum raw_token_cli_case {
	RAW_TOKEN_VALID,
	RAW_TOKEN_EXTRA_MESSAGES,
	RAW_TOKEN_MISSING_PACK,
	RAW_TOKEN_DUPLICATE,
	RAW_TOKEN_SERVE,
	RAW_TOKEN_EMPTY,
	RAW_TOKEN_IGNORE_END,
	RAW_TOKEN_IGNORE_END_INVALID,
	RAW_TOKEN_CLI_CASES
};

static bool raw_token_cli_case(enum raw_token_cli_case test)
{
	char program[] = "anemone", generate[] = "generate", serve[] = "serve",
	     input[] = "--prompt_token_ids=fixture.json",
	     empty[] = "--prompt_token_ids=", ignore[] = "--ignore_eos=1",
	     invalid_ignore[] = "--ignore_eos=2", messages[] = "messages",
	     tables[] = "tables", weights[] = "weights";
	char *arguments[TEST_ARGUMENT_CAPACITY] = {
		program, test == RAW_TOKEN_SERVE ? serve : generate
	};
	int count = TEST_OPTION_START;
	arguments[count++] = test == RAW_TOKEN_EMPTY ? empty : input;
	if (test == RAW_TOKEN_DUPLICATE)
		arguments[count++] = input;
	if (test == RAW_TOKEN_IGNORE_END ||
	    test == RAW_TOKEN_IGNORE_END_INVALID)
		arguments[count++] =
			test == RAW_TOKEN_IGNORE_END ? ignore : invalid_ignore;
	if (test == RAW_TOKEN_EXTRA_MESSAGES)
		arguments[count++] = messages;
	arguments[count++] = tables;
	if (test != RAW_TOKEN_MISSING_PACK)
		arguments[count++] = weights;
	const bool expected = test == RAW_TOKEN_VALID ||
			      test == RAW_TOKEN_IGNORE_END;
	const bool parsed = parse_arguments(count, arguments);
	return parsed == expected &&
	       (!parsed ||
		(prompt_token_ids_path != NULL && copy_count == 1u &&
		 strcmp(front_end_paths[MESSAGES_FILE], "fixture.json") == 0 &&
		 strcmp(front_end_paths[TABLES_FILE], "tables") == 0 &&
		 strcmp(copy_paths[0], "weights") == 0 &&
		 ignore_eos == (test == RAW_TOKEN_IGNORE_END ? 1u : 0u)));
}

static bool isolated_raw_token_cli_case(enum raw_token_cli_case test)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(raw_token_cli_case(test) ? 0 : 1);
	int status = 0;
	return child > 0 && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* The matrix job42 recipe is kept raw: no axis tuple supplies an explicit draft policy or the new guard. Dummy
 * positional files are never opened by these parser/startup checks. Each scenario forks before resolving defaults. */
static const char *const prompt_chunks_job42_options[] = {
	"--placement=tp4_exl3",
	"--numerics=relaxed",
	"--tp_wire_bf16=1",
	"--cmp_order=reference",
	"--linear_order=1",
	"--linear_profile=0",
	"--pro_emulation=0",
	"--exl3_expert_parts=4",
	"--exl3_tc_moe=1",
	"--tp_head_mma=1",
	"--tp_trunk_mma=1",
	"--tp_ordered_wide=1",
	"--tp_head_shards=1",
	"--tp_head_stream=1",
	"--tp_draft_shards=1",
	"--rows=8",
	"--full_steps=1",
	"--prefill_cone=1",
	"--chunks_in_flight=1",
	"--step_graphs=1",
	"--speculative=2",
	"--draft=dspark",
	"--draft_block=5",
	"--draft_positions=5",
	"--card_memory_kept_free_mib=0",
	"--wide_rows=1024",
	"--batch_rows=8,8,12,12,16,24,32,48",
	"--batch_verifiers=1,2,2,4,4,4,8,8",
	"--batch_wide_head=1",
	"--batch_draft_rows=1",
	"--tp_draft_layers=1",
	"--session_slots=8",
	"--context_tokens=65536",
	"--prefix_reuse=0",
	"--prefill_first=0"
};

enum prompt_chunks_recipe {
	PROMPT_CHUNKS_BATCH,
	PROMPT_CHUNKS_THIN,
	PROMPT_CHUNKS_PP5
};
struct prompt_chunks_case {
	const char *name;
	const char *command;
	enum prompt_chunks_recipe recipe;
	const char *replace[TEST_EXTRA_CAPACITY];
	bool parse_expected;
	uint32_t selected;
};

static bool prompt_chunks_option_matches(const char *first, const char *second)
{
	const size_t bytes = strcspn(first, "=");
	return bytes == strcspn(second, "=") &&
	       strncmp(first, second, bytes) == 0;
}

static bool parse_prompt_chunks_case(const struct prompt_chunks_case *test,
				     bool reverse)
{
	char program[] = "anemone", serve[] = "serve", generate[] = "generate",
	     messages[] = "messages", tables[] = "tables",
	     weights[] = "weights", original[] = "--placement=pp5",
	     single[] = "--session_slots=1", axes_off[] = TEST_AXES_OFF;
	/* The engine's raw defaults under these recipes: --axes=off (stage 3), so no base is inserted. */
	char *arguments[TEST_ARGUMENT_CAPACITY] = {
		program, strcmp(test->command, "serve") == 0 ? serve : generate,
		axes_off
	};
	char *copies[TEST_ARGUMENT_CAPACITY] = { 0 };
	int count = TEST_OPTION_START + 1;
	if (test->recipe == PROMPT_CHUNKS_PP5) {
		arguments[count++] = original;
	} else {
		const size_t options = sizeof(prompt_chunks_job42_options) /
				       sizeof(prompt_chunks_job42_options[0]);
		for (size_t turn = 0; turn < options; turn++) {
			const size_t index = reverse ? options - 1u - turn :
						       turn;
			const char *option = prompt_chunks_job42_options[index];
			bool replaced = false;
			for (size_t extra = 0; extra < TEST_EXTRA_CAPACITY;
			     extra++)
				replaced =
					replaced ||
					(test->replace[extra] != NULL &&
					 prompt_chunks_option_matches(
						 option, test->replace[extra]));
			if (test->recipe == PROMPT_CHUNKS_THIN &&
			    (strncmp(option, "--batch_", strlen("--batch_")) ==
				     0 ||
			     strncmp(option, "--session_slots=",
				     strlen("--session_slots=")) == 0))
				replaced = true;
			/* Generate inherits its single session and has no serving/cache scheduler options. */
			if (strcmp(test->command, "generate") == 0 &&
			    (prompt_chunks_option_matches(option,
							  "--prefix_reuse=") ||
			     prompt_chunks_option_matches(option,
							  "--prefill_first=") ||
			     prompt_chunks_option_matches(option,
							  "--session_slots=")))
				replaced = true;
			if (replaced)
				continue;
			copies[count] = strdup(option);
			if (copies[count] == NULL)
				goto allocation_failed;
			arguments[count] = copies[count];
			count++;
		}
		bool slots_given = false; /* a case's own --session_slots */
		for (size_t extra = 0; extra < TEST_EXTRA_CAPACITY; extra++)
			slots_given = slots_given ||
				      (test->replace[extra] != NULL &&
				       prompt_chunks_option_matches(
					       single, test->replace[extra]));
		if (test->recipe == PROMPT_CHUNKS_THIN &&
		    strcmp(test->command, "serve") == 0 && !slots_given)
			arguments[count++] = single;
	}
	for (size_t extra = 0; extra < TEST_EXTRA_CAPACITY; extra++) {
		if (test->replace[extra] == NULL)
			continue;
		copies[count] = strdup(test->replace[extra]);
		if (copies[count] == NULL)
			goto allocation_failed;
		arguments[count] = copies[count];
		count++;
	}
	if (strcmp(test->command, "generate") == 0)
		arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	bool passed = axis_expand(count, arguments, &expanded);
	if (passed) {
		passed = axes_off_untouched(&expanded, count, arguments);
		const bool parsed =
			parse_arguments(expanded.count, expanded.values);
		passed = passed && parsed == test->parse_expected;
		if (parsed) {
			passed = passed &&
				 prefill_prompt_chunks == test->selected &&
				 startup_placement_status() ==
					 PROGRAM_SUCCEEDED &&
				 batch_axes_admitted();
			if (test->selected != 0 && test->replace[0] == NULL)
				passed =
					passed && prefill_first == 0 &&
					prefill_order == 0 &&
					prefill_decode_rows == 0 &&
					ds41f_batch_core_once ==
						TEST_BATCH_POOL_DEFERRED_CORE &&
					draft_policy.depth_policy ==
						DRAFT_DEPTH_RATE &&
					memcmp(batch_step_us,
					       ds41f_batch_menus[DS41F_MENU_MAPS]
						       .step_us,
					       sizeof(batch_step_us)) == 0;
		}
	}
	axis_arguments_free(&expanded);
	for (size_t index = 0; index < TEST_ARGUMENT_CAPACITY; index++)
		free(copies[index]);
	return passed;
allocation_failed:
	for (size_t index = 0; index < TEST_ARGUMENT_CAPACITY; index++)
		free(copies[index]);
	return false;
}

static bool isolated_prompt_chunks_cases(void)
{
	static const struct prompt_chunks_case cases[] = {
		{ "job42 omitted guard",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { NULL },
		  true,
		  0 },
		{ "explicit mixing fallback",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_prompt_chunks=0" },
		  true,
		  0 },
		{ "explicit guard",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_prompt_chunks=1" },
		  true,
		  1 },
		{ "reserved scheduler",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_first=1" },
		  true,
		  0 },
		{ "value outside public range",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_prompt_chunks=2" },
		  false,
		  0 },
		{ "duplicate guard",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_prompt_chunks=0", "--prefill_prompt_chunks=1" },
		  false,
		  0 },
		{ "old core",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--batch_core_once=2" },
		  true,
		  0 },
		{ "alternate menu",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--batch_rows=48", "--batch_verifiers=8" },
		  true,
		  0 },
		/* a TP split's THIN serve takes the guard (7 Dec 2026: mixed, a prompt's chunk rows ran in the
		 * decoders' thin program and parted from solo), one session too (21 Dec 2026: no other session's rows
		 * reach its steps, and one slot and several keep one session folder); explicit mixing is kept */
		{ "THIN one session",
		  "serve",
		  PROMPT_CHUNKS_THIN,
		  { "--session_slots=1" },
		  true,
		  1 },
		{ "THIN one session mixing",
		  "serve",
		  PROMPT_CHUNKS_THIN,
		  { "--prefill_prompt_chunks=0" },
		  true,
		  0 },
		{ "THIN several sessions",
		  "serve",
		  PROMPT_CHUNKS_THIN,
		  { "--session_slots=8" },
		  true,
		  1 },
		{ "THIN most sessions",
		  "serve",
		  PROMPT_CHUNKS_THIN,
		  { "--session_slots=max" },
		  true,
		  1 },
		{ "THIN several sessions mixing",
		  "serve",
		  PROMPT_CHUNKS_THIN,
		  { "--session_slots=8", "--prefill_prompt_chunks=0" },
		  true,
		  0 },
		{ "PP5 unaffected",
		  "serve",
		  PROMPT_CHUNKS_PP5,
		  { NULL },
		  true,
		  0 },
		{ "generate unaffected",
		  "generate",
		  PROMPT_CHUNKS_THIN,
		  { NULL },
		  true,
		  0 },
		{ "explicit RATE policy",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--draft_policy=2" },
		  true,
		  0 },
		{ "row-owned sums",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--tp_ring_column_owners=0" },
		  true,
		  0 },
		{ "prefill cap",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_chunk_rows=256" },
		  true,
		  0 },
		{ "decode cap",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_decode_rows=256" },
		  true,
		  0 },
		{ "tail disabled",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_tail_rows=0" },
		  true,
		  0 },
		{ "front tail disabled",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_front_tail=0" },
		  true,
		  0 },
		{ "thin tail enabled",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_thin_tail=1" },
		  true,
		  0 },
		{ "ordered prompts",
		  "serve",
		  PROMPT_CHUNKS_BATCH,
		  { "--prefill_order=2" },
		  true,
		  0 }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		for (unsigned order = 0; order < TEST_OPTION_ORDERS; order++) {
			axis_cases_run++;
			const pid_t child = fork();
			if (child == 0)
				_exit(parse_prompt_chunks_case(cases + index,
							       order != 0) ?
					      0 :
					      1);
			int status = 0;
			const bool child_passed =
				child > 0 &&
				waitpid(child, &status, 0) == child &&
				WIFEXITED(status) && WEXITSTATUS(status) == 0;
			if (!child_passed)
				(void)fprintf(
					stderr,
					"failed prompt chunk defaults: %s (reverse%u)\n",
					cases[index].name, order);
			passed = child_passed && passed;
		}
	}
	return passed;
}

/* The rounds between a prompt's chunks by default (cli_options.c's thin_rounds_apply): a TP split's THIN serve of
 * several sessions alone, its whole wide rows and the share; max resolved to one session gives none. */
static bool thin_rounds_cases(void)
{
	static const struct {
		struct prompt_chunks_case parse;
		uint32_t rows, share;
		bool single; /* max resolves to one session (single_session_defaults) */
	} cases[] = { { { "several sessions",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=8" },
			  true,
			  1 },
			TEST_BATCH_WIDE_ROWS,
			PREFILL_DECODE_DEFAULT_SHARE,
			false },
		      { { "most sessions",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=max" },
			  true,
			  1 },
			TEST_BATCH_WIDE_ROWS,
			PREFILL_DECODE_DEFAULT_SHARE,
			false },
		      { { "most sessions, one fits",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=max" },
			  true,
			  1 },
			0,
			0,
			true },
		      { { "one session",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=1" },
			  true,
			  1 },
			0,
			0,
			false },
		      { { "given share",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=8", "--prefill_decode_share=0" },
			  true,
			  1 },
			TEST_BATCH_WIDE_ROWS,
			0,
			false },
		      { { "given rows",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=8", "--prefill_decode_rows=0" },
			  true,
			  1 },
			0,
			0,
			false },
		      { { "a forked session",
			  "serve",
			  PROMPT_CHUNKS_THIN,
			  { "--session_slots=8", "--session_fork=1",
			    "--prefill_first=1" },
			  true,
			  1 },
			0,
			0,
			false },
		      { { "BATCH without its recipe",
			  "serve",
			  PROMPT_CHUNKS_BATCH,
			  { NULL },
			  true,
			  0 },
			0,
			0,
			false },
		      { { "generate",
			  "generate",
			  PROMPT_CHUNKS_THIN,
			  { NULL },
			  true,
			  0 },
			0,
			0,
			false } };
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(parse_prompt_chunks_case(&cases[index].parse,
						       false) &&
					      (!cases[index].single ||
					       single_session_defaults(
						       NULL, NULL) == NULL) &&
					      prefill_decode_rows ==
						      cases[index].rows &&
					      prefill_decode_share ==
						      cases[index].share ?
				      0 :
				      1);
		int status = 0;
		const bool child_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!child_passed)
			(void)fprintf(stderr, "failed thin rounds: %s\n",
				      cases[index].parse.name);
		passed = passed && child_passed;
	}
	return passed;
}

/* A fast row's argv: its balanced row's but for --layout (PP5 fast's swap) and, where added is not NULL, the fast
 * set's knob once among the settings (PP5's pool records, TP4_FITQ's integer sums). */
static bool settings_but_layout(const char *fast, const char *balanced,
				const char *added)
{
	const bool pooled = added != NULL;
	char *const copies[] = { strdup(fast), strdup(balanced) };
	char *kept[TEST_ROW_SIDES][TEST_ARGUMENT_CAPACITY];
	size_t counts[TEST_ROW_SIDES] = { 0, 0 };
	bool passed = copies[0] != NULL && copies[1] != NULL;
	for (size_t side = 0; passed && side < TEST_ROW_SIDES; side++) {
		char *save = NULL;
		for (char *setting = strtok_r(copies[side], "\n", &save);
		     setting != NULL && counts[side] < TEST_ARGUMENT_CAPACITY;
		     setting = strtok_r(NULL, "\n", &save))
			if (strncmp(setting, TEST_LAYOUT_KEY,
				    strlen(TEST_LAYOUT_KEY)) != 0)
				kept[side][counts[side]++] = setting;
	}
	if (passed &&
	    pooled) /* the fast set's knob comes first, among the sets */
		passed = counts[0] == counts[1] + 1u;
	else
		passed = passed && counts[0] == counts[1];
	size_t fast_index = 0;
	for (size_t index = 0; passed && index < counts[1]; index++) {
		if (pooled && strcmp(kept[0][fast_index], added) == 0)
			fast_index++;
		passed = strcmp(kept[0][fast_index++], kept[1][index]) == 0;
	}
	if (passed && pooled && fast_index < counts[0])
		passed = strcmp(kept[0][fast_index], added) == 0;
	free(copies[0]);
	free(copies[1]);
	return passed;
}

static bool compatible_fast_plans(const struct axis_choice *choices,
				  size_t count)
{
	bool passed = true;
	for (size_t index = 0; index < count; index++) {
		const struct axis_choice *fast = &choices[index];
		if (strcmp(fast->value[TEST_EXACTNESS], "fast") != 0)
			continue;
		const struct axis_choice *balanced =
			find_choice(choices, count, fast->value[TEST_CATEGORY],
				    "balanced", fast->value[TEST_CONCURRENCY],
				    fast->value[TEST_FOCUS], fast->gpu_split);
		passed = passed && balanced != NULL;
		if (balanced == NULL)
			continue;
		if (balanced->hold[0] != '\0') {
			passed = passed && fast->hold[0] != '\0';
			continue;
		}
		/* its fast set: PP5's pool records (the layouts swapped), TP4_FITQ's integer sums with category=code */
		const bool pp5 = strcmp(fast->gpu_split, "pp5") == 0;
		const char *const category = fast->value[TEST_CATEGORY];
		const bool on_fitq = strcmp(fast->gpu_split, "tp4_fitq") == 0;
		const bool code = strcmp(category, "code") == 0;
		const bool fitq = on_fitq && code;
		const char *const added = pp5  ? TEST_FAST_POOL :
					  fitq ? TEST_FAST_SUMS :
						 NULL;
		if (added != NULL) {
			passed = passed && fast->hold[0] == '\0' &&
				 settings_but_layout(fast->settings,
						     balanced->settings,
						     added) &&
				 settings_but_layout(fast->serve_settings,
						     balanced->serve_settings,
						     NULL) &&
				 settings_but_layout(
					 fast->generate_settings,
					 balanced->generate_settings,
					 fast->generate_settings[0] != '\0' ?
						 added :
						 NULL) &&
				 strncmp(fast->error_class,
					 "lossy: ", strlen("lossy: ")) == 0;
			if (pp5)
				continue;
		} else
			passed = passed && fast->hold[0] == '\0' &&
				 strcmp(fast->settings, balanced->settings) ==
					 0 &&
				 strcmp(fast->serve_settings,
					balanced->serve_settings) == 0 &&
				 strcmp(fast->generate_settings,
					balanced->generate_settings) == 0 &&
				 strcmp(fast->error_class,
					balanced->error_class) == 0;
		if (strcmp(fast->weight_family, "exl3") == 0 &&
		    strcmp(fast->gpu_split, "pp5_a4nx") != 0 &&
		    strcmp(fast->value[TEST_CATEGORY], "code") == 0 &&
		    strcmp(fast->value[TEST_CONCURRENCY], "single") == 0 &&
		    strcmp(fast->value[TEST_FOCUS], "decode") == 0) {
			struct axis_test_case override = {
				.choice = fast,
				.command = "serve",
				.placement = fast->gpu_split,
				.extra = { "--wide_rows=1024" },
				.expand_expected = true,
				.parse_expected = true,
				.placement_expected = true,
				.batch_expected = true,
				.destination = TEST_WIDE_ROWS
			};
			passed = isolated_tuple_case(&override) && passed;
			override.extras_first = true;
			passed = isolated_tuple_case(&override) && passed;
		}
		/* TP4_FITQ: --fitq_decode_integer_sums 5 at code's fast tuple, 0 at its balanced tuple and at another
		 * category's fast tuple; an explicit 0, before or after the axes, 0 at code's fast tuple */
		if (on_fitq && (code || strcmp(category, "prose") == 0) &&
		    strcmp(fast->value[TEST_CONCURRENCY], "single") == 0 &&
		    strcmp(fast->value[TEST_FOCUS], "decode") == 0) {
			struct axis_test_case sums = {
				.choice = fast,
				.command = "serve",
				.placement = fast->gpu_split,
				.expand_expected = true,
				.parse_expected = true,
				.placement_expected = true,
				.batch_expected = true,
				.destination = code ? TEST_FITQ_SUMS_FAST :
						      TEST_FITQ_SUMS_DEFAULT
			};
			passed = isolated_tuple_case(&sums) && passed;
			if (code) {
				sums.extra[0] = TEST_FITQ_SUMS_ZERO;
				sums.destination = TEST_FITQ_SUMS_DEFAULT;
				passed = isolated_tuple_case(&sums) && passed;
				sums.extras_first = true;
				passed = isolated_tuple_case(&sums) && passed;
				sums = (struct axis_test_case){
					.choice = balanced,
					.command = "serve",
					.placement = balanced->gpu_split,
					.expand_expected = true,
					.parse_expected = true,
					.placement_expected = true,
					.batch_expected = true,
					.destination = TEST_FITQ_SUMS_DEFAULT
				};
				passed = isolated_tuple_case(&sums) && passed;
			}
		}
	}
	size_t retained_count = 0;
	const struct axis_retained_route *retained =
		axis_retained_routes_entry(&retained_count);
	passed = passed && retained_count > 0;
	for (size_t index = 0; index < retained_count; index++)
		passed = passed && retained[index].hold[0] != '\0' &&
			 retained[index].fallback[0] != '\0' &&
			 retained[index].constraints[0] != '\0';
	return passed;
}

/* Retain the banked raw qualification and metrics interaction when no axis
 * selects that route. Real parser, geometry and linked-module checks only. */
static bool raw_banked_qualification(const bool with_metrics)
{
	static const char *const options[] = {
		"serve",
		"--placement=pp5",
		"--numerics=exact",
		"--cmp_order=reference",
		"--linear_order=1",
		"--linear_profile=0",
		"--pro_emulation=0",
		"--card_order=0,1,3,4,2",
		("--layout=" TEST_ORIGINAL_LAYOUT),
		"--wide_rows=1024",
		"--rows=8",
		"--full_steps=1",
		"--prefill_cone=1",
		"--chunks_in_flight=1",
		"--step_graphs=1",
		"--draft=dspark",
		"--draft_block=5",
		"--draft_positions=5",
		"--card_memory_kept_free_mib=0",
		"--original_head_offload=2",
		"--pipeline_steps=5",
		"--official_hc_rows=0",
		"--official_reference=0",
		"--context_tokens=65536",
		"--draft_policy=1",
		"--draft_base_us=12700",
		"--draft_tail_us=2200",
		"--draft_row_us=2700",
		"--draft_learned_acceptance=0",
		"--draft_session_acceptance=6",
		"--batch_plan_ties=0",
		"--tp_pipeline_overlap=0",
		"--original_chunk_core=0",
		"--original_dense_staged=0",
		"--original_wide_experts=0",
		"--session_slots=8",
		"--prefix_reuse=1",
		"--prefill_order=0",
		"--original_batch=0",
	};
	const pid_t child = fork();
	if (child == 0) {
		char program[] = "raw-banked", tables[] = "front_end.tables",
		     pack_path[] = "original.anemone";
		char metrics_on[] = "--metrics=1",
		     metrics_off[] = "--metrics=0";
		char *arguments[TEST_ARGUMENT_CAPACITY] = { program };
		char *copies[sizeof(options) / sizeof(options[0])] = { 0 };
		int count = 1;
		bool good = true;
		for (size_t index = 0;
		     index < sizeof(options) / sizeof(options[0]); index++) {
			copies[index] = strdup(options[index]);
			if (copies[index] == NULL) {
				good = false;
				break;
			}
			arguments[count] = copies[index];
			count++;
		}
		arguments[count] = with_metrics ? metrics_on : metrics_off;
		count++;
		arguments[count] = tables;
		count++;
		arguments[count] = pack_path;
		count++;
		if (good)
			good = parse_arguments(count, arguments);
		if (good)
			good = startup_placement_status() == STATUS_OK;
		static const struct axis_choice fixture = {
			.value = { "balanced", "balanced", "single", "decode" },
			.weight_family = "original",
			.gpu_split = "pp5"
		};
		if (good)
			good = original_tuple_geometry(&fixture, "serve") &&
			       metrics == (with_metrics ? 1u : 0u);
		for (size_t index = 0;
		     index < sizeof(copies) / sizeof(copies[0]); index++)
			free(copies[index]);
		_exit(good ? 0 : 1);
	}
	int status = 0;
	bool passed = false;
	if (child > 0) {
		const pid_t waited = waitpid(child, &status, 0);
		passed = waited == child && WIFEXITED(status) &&
			 WEXITSTATUS(status) == 0;
	}
	axis_cases_run++;
	return passed;
}

#define TEST_ENGRAM_OPTIONS 5u
#define TEST_ENGRAM_CACHE_MIB 256u
#define TEST_ENGRAM_CACHE_MOST_MIB 32768u
#define TEST_ENGRAM_HALF 50u
#define TEST_ENGRAM_HOT_SHA256 \
	"--engram_hot_sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
/* An engine argument vector: the command, the options, then its files. Returns the count. */
static int
engram_arguments(const char *const *options, bool generate,
		 char values[TEST_ARGUMENT_CAPACITY][TEST_OPTION_BYTES],
		 char *arguments[TEST_ARGUMENT_CAPACITY])
{
	int count = 0;
	const char *first[] = { "engine", generate ? "generate" : "serve" };
	for (size_t word = 0; word < sizeof(first) / sizeof(first[0]); word++) {
		(void)snprintf(values[count], sizeof(values[count]), "%s",
			       first[word]);
		arguments[count] = values[count];
		count++;
	}
	for (uint32_t option = 0;
	     option < TEST_ENGRAM_OPTIONS && options[option] != NULL;
	     option++) {
		(void)snprintf(values[count], sizeof(values[count]), "%s",
			       options[option]);
		arguments[count] = values[count];
		count++;
	}
	const char *files[] = { "prompt.json", "tokenizer.bin",
				"model.anemone" };
	for (size_t file = generate ? 0u : 1u;
	     file < sizeof(files) / sizeof(files[0]); file++) {
		(void)snprintf(values[count], sizeof(values[count]), "%s",
			       files[file]);
		arguments[count] = values[count];
		count++;
	}
	arguments[count] = NULL;
	return count;
}

/* parses: the parse and the settings after the storage profile (engram_settings_resolve) both accept. */
static bool engram_parser_cases(void)
{
	static const struct {
		const char *options[TEST_ENGRAM_OPTIONS];
		bool generate, parses;
		uint32_t percent, io, cache, turbo;
		/* the default serving PP5, PP5_A4NX, TP4_PRO, TP4_EXL3 or TP4_FITQ from disk tables */
		uint32_t step_io;
		const char *sources;
	} cases[] = {
		{ { NULL }, false, true, ENGRAM_RAM_PERCENT, 0, 0, 0, 0, NULL },
		{ { "--engram_ram_percent=50", "--engram_io=1",
		    "--engram_cache_mib=256", "--turbo-nvme-engrams=1",
		    "--engram_sources=/table-a,/table-b" },
		  false,
		  true,
		  TEST_ENGRAM_HALF,
		  1,
		  TEST_ENGRAM_CACHE_MIB,
		  1,
		  1,
		  "/table-a,/table-b" },
		{ { "--engram_ram_percent=0" }, false, true, 0, 0, 0, 0, 1, NULL },
		{ { "--placement=tp4_pro", "--engram_ram_percent=0" },
		  false,
		  true,
		  0,
		  0,
		  0,
		  0,
		  1,
		  NULL },
		{ { "--placement=tp4_fitq", "--engram_ram_percent=0" },
		  false,
		  true,
		  0,
		  0,
		  0,
		  0,
		  1,
		  NULL },
		{ { "--placement=tp4_exl3", "--engram_ram_percent=0" },
		  false,
		  true,
		  0,
		  0,
		  0,
		  0,
		  1,
		  NULL },
		{ { "--placement=pp5_a4nx", "--engram_ram_percent=0" },
		  false,
		  true,
		  0,
		  0,
		  0,
		  0,
		  1,
		  NULL },
		/* the other GPU splits keep the per-row gathers until measured there */
		{ { "--placement=tp4_a4nx", "--engram_ram_percent=0" },
		  false,
		  true,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		/* an explicit 0 keeps the per-row gathers */
		{ { "--engram_ram_percent=0", "--engram_step_io=0" },
		  false,
		  true,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_ram_percent=0", "--engram_io=1",
		    "--engram_sources=/table-a" },
		  true,
		  true,
		  0,
		  1,
		  0,
		  0,
		  0,
		  "/table-a" },
		{ { "--engram_ram_percent=101" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_ram_percent=0", "--engram_cache_mib=32768" },
		  false,
		  true,
		  0,
		  0,
		  TEST_ENGRAM_CACHE_MOST_MIB,
		  0,
		  1,
		  NULL },
		{ { "--engram_ram_percent=0", "--engram_cache_mib=32769" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_ram_percent=0", "--engram_io=2" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_ram_percent=0", "--turbo-nvme-engrams=2" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_ram_percent=0", "--engram_ram_percent=50" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_ram_percent=0", "--engram_sources=" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_cache_mib=1" }, false, false, 0, 0, 0, 0, 0, NULL },
		{ { "--engram_io=1" }, false, false, 0, 0, 0, 0, 0, NULL },
		{ { "--turbo-nvme-engrams=1" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_sources=/table-a" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		/* generate takes the hot set beside its sources; a hot set needs its SHA-256 and a disk store */
		{ { "--engram_ram_percent=0", "--engram_io=1",
		    "--engram_sources=/table-a", "--engram_hot_set=/hot",
		    TEST_ENGRAM_HOT_SHA256 },
		  true,
		  true,
		  0,
		  1,
		  0,
		  0,
		  0,
		  "/table-a" },
		{ { "--engram_ram_percent=0", "--engram_hot_set=/hot" },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL },
		{ { "--engram_hot_set=/hot", TEST_ENGRAM_HOT_SHA256 },
		  false,
		  false,
		  0,
		  0,
		  0,
		  0,
		  0,
		  NULL }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const pid_t child = fork();
		if (child == 0) {
			char values[TEST_ARGUMENT_CAPACITY][TEST_OPTION_BYTES];
			char *arguments[TEST_ARGUMENT_CAPACITY];
			const int count = engram_arguments(
				cases[index].options, cases[index].generate,
				values, arguments);
			const bool parsed = parse_arguments(count, arguments) &&
					    engram_settings_resolve();
			bool matches = parsed == cases[index].parses;
			if (parsed)
				matches = matches &&
					  engram_ram_percent ==
						  cases[index].percent &&
					  engram_io == cases[index].io &&
					  engram_cache_mib ==
						  cases[index].cache &&
					  engram_step_io ==
						  cases[index].step_io &&
					  turbo_nvme_engrams ==
						  cases[index].turbo &&
					  ((engram_sources_text == NULL &&
					    cases[index].sources == NULL) ||
					   (engram_sources_text != NULL &&
					    cases[index].sources != NULL &&
					    strcmp(engram_sources_text,
						   cases[index].sources) == 0));
			_exit(matches ? 0 : 1);
		}
		int status = 0;
		passed = child > 0 && waitpid(child, &status, 0) == child &&
			 WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
			 passed;
		axis_cases_run++;
	}
	return passed;
}

#define TEST_READERS_DEFAULT \
	4u /* the PP loader's readers a copy since the real PP5 serve loads of 15 Nov 2026 */
#define TEST_READERS_EARLIER \
	2u /* the default before it, which the knob still reaches */
#define TEST_READERS_FOLDER \
	16u /* the default from a safetensors folder since the loads of 20 Dec 2026 */
/* The PP loader's readers a copy, for generate and serve: the source's default without the knob, and
 * --reader_threads_per_copy=2 from either when it is given. */
static bool loader_readers_cases(void)
{
	static const struct {
		const char *options[TEST_ENGRAM_OPTIONS];
		uint32_t readers;
		uint32_t folder_readers;
	} cases[] = { { { NULL }, TEST_READERS_DEFAULT, TEST_READERS_FOLDER },
		      { { "--reader_threads_per_copy=2" },
			TEST_READERS_EARLIER,
			TEST_READERS_EARLIER } };
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		for (unsigned generate = 0; generate < TEST_OPTION_ORDERS;
		     generate++) {
			const uint32_t readers = cases[index].readers;
			const pid_t child = fork();
			if (child == 0) {
				char values[TEST_ARGUMENT_CAPACITY]
					   [TEST_OPTION_BYTES];
				char *arguments[TEST_ARGUMENT_CAPACITY];
				const int count = engram_arguments(
					cases[index].options, generate != 0,
					values, arguments);
				const bool reached =
					parse_arguments(count, arguments) &&
					load_readers_per_copy(
						reader_threads_per_copy,
						false) == readers &&
					load_readers_per_copy(
						reader_threads_per_copy,
						true) ==
						cases[index].folder_readers;
				_exit(reached ? 0 : 1);
			}
			int status = 0;
			const bool matched =
				child > 0 &&
				waitpid(child, &status, 0) == child &&
				WIFEXITED(status) && WEXITSTATUS(status) == 0;
			if (!matched)
				(void)fprintf(
					stderr,
					"readers a copy: case %zu (%s) is not %u\n",
					index, generate ? "generate" : "serve",
					readers);
			passed = matched && passed;
			axis_cases_run++;
		}
	return passed;
}

#define TEST_STEP_COPIES 3u
#define TEST_PATH_BYTES 512u
#define TEST_DIRECTORY_BYTES 256u
#define TEST_STEP_WAIT_SHARE \
	2u /* a step's whole wait (its read deadline times copies + 1) in half the cards' wait limit */
#define TEST_PROFILE_RAM_PERCENT \
	0u /* what storage_profile_apply leaves from a tuned turbo_engram: the tuner writes ram_percent 0 */
/* A storage profile puts the tables on disk after the parse: step I/O's default and its guards follow the final ram
 * percent, so profile-driven PP5, TP4_PRO and TP4_EXL3 serving gets the default and takes the explicit knobs, which the
 * parse refused before. */
static bool engram_profile_cases(void)
{
	static const struct {
		const char *options[TEST_ENGRAM_OPTIONS];
		bool generate, accepted;
		uint32_t step_io;
	} cases[] = {
		{ { NULL }, false, true, 1 },
		{ { "--placement=tp4_pro" }, false, true, 1 },
		{ { "--placement=tp4_exl3" }, false, true, 1 },
		{ { "--placement=tp4_exl3", "--engram_step_io=0" },
		  false,
		  true,
		  0 },
		{ { "--placement=tp4_a4nx" }, false, true, 0 },
		{ { "--engram_step_io=0" }, false, true, 0 },
		{ { "--engram_step_io=1" }, false, true, 1 },
		{ { "--engram_hot_set=/hot", TEST_ENGRAM_HOT_SHA256 },
		  false,
		  true,
		  1 },
		{ { NULL }, true, true, 0 },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const pid_t child = fork();
		if (child == 0) {
			char values[TEST_ARGUMENT_CAPACITY][TEST_OPTION_BYTES];
			char *arguments[TEST_ARGUMENT_CAPACITY];
			const int count = engram_arguments(
				cases[index].options, cases[index].generate,
				values, arguments);
			const bool parsed = parse_arguments(count, arguments);
			engram_ram_percent = TEST_PROFILE_RAM_PERCENT;
			const bool accepted = parsed &&
					      engram_settings_resolve();
			_exit(accepted == cases[index].accepted &&
					      (!accepted ||
					       engram_step_io ==
						       cases[index].step_io) ?
				      0 :
				      1);
		}
		int status = 0;
		passed = child > 0 && waitpid(child, &status, 0) == child &&
			 WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
			 passed;
		axis_cases_run++;
	}
	return passed;
}

/* Stage 3: the knobs a base omits as its split's raw engine defaults, read as the parser leaves them. */
static const struct {
	const char *key;
	const uint32_t *value;
} raw_default_numbers[] = {
	{ "--linear_profile", &linear_profile },
	{ "--linear_order", &linear_order },
	{ "--pro_emulation", &pro_emulation },
	{ "--full_steps", &full_steps },
	{ "--chunks_in_flight", &chunks_in_flight },
	{ "--draft_block", &draft_block },
	{ "--card_memory_kept_free_mib", &card_memory_kept_free_mib },
	{ "--official_hc_rows", &ds41f_official_hc_rows },
	{ "--tp_pipeline_overlap", &tp_pipeline_overlap },
	{ "--original_chunk_core", &ds41f_original_chunk_core },
	{ "--original_dense_staged", &ds41f_original_dense_staged },
	{ "--batch_plan_ties", &batch_plan_ties },
	{ "--draft_learned_acceptance", &draft_learned_acceptance },
	{ "--draft_session_acceptance", &draft_session_acceptance },
	{ "--draft_base_us", &draft_policy.base_us },
	{ "--draft_tail_us", &draft_policy.tail_us },
	{ "--draft_row_us", &draft_policy.row_us }
};
/* the numbers above, then numerics and cmp_order */
#define RAW_DEFAULT_ENUMS 2u
#define RAW_DEFAULT_VALUES                                              \
	(sizeof(raw_default_numbers) / sizeof(raw_default_numbers[0]) + \
	 RAW_DEFAULT_ENUMS)

/* One parse of a split's command, with the pin or without it, in a child: every defaulted value, through a pipe. */
static bool raw_default_parse(const char *split, const char *pin, bool serving,
			      uint64_t values[RAW_DEFAULT_VALUES])
{
	int channel[TEST_PIPE_ENDS];
	if (pipe(channel) != 0)
		return false;
	const pid_t child = fork();
	if (child == 0) {
		(void)close(channel[0]);
		char program[] = "anemone", generate[] = "generate",
		     serve[] = "serve", messages[] = "messages",
		     tables[] = "tables", weights[] = "weights",
		     placement[TEST_PLACEMENT_BYTES], pinned[TEST_OPTION_BYTES];
		(void)snprintf(placement, sizeof(placement), "--placement=%s",
			       split);
		(void)snprintf(pinned, sizeof(pinned), "%s",
			       pin != NULL ? pin : "");
		char *arguments[TEST_ARGUMENT_CAPACITY] = {
			program, serving ? serve : generate, placement
		};
		int count = TEST_OPTION_START + 1;
		if (pin != NULL)
			arguments[count++] = pinned;
		if (!serving)
			arguments[count++] = messages;
		arguments[count++] = tables;
		arguments[count++] = weights;
		uint64_t parsed[RAW_DEFAULT_VALUES] = { 0 };
		const bool good = parse_arguments(count, arguments);
		for (size_t index = 0;
		     index + RAW_DEFAULT_ENUMS < RAW_DEFAULT_VALUES; index++)
			parsed[index] = *raw_default_numbers[index].value;
		parsed[RAW_DEFAULT_VALUES - RAW_DEFAULT_ENUMS] =
			(uint64_t)numerics;
		parsed[RAW_DEFAULT_VALUES - 1u] = (uint64_t)cmp_order;
		_exit(good && write(channel[1], parsed, sizeof(parsed)) ==
					      (ssize_t)sizeof(parsed) ?
			      0 :
			      1);
	}
	(void)close(channel[1]);
	const bool read_all =
		child > 0 &&
		read(channel[0], values,
		     RAW_DEFAULT_VALUES * sizeof(values[0])) ==
			(ssize_t)(RAW_DEFAULT_VALUES * sizeof(values[0]));
	(void)close(channel[0]);
	int status = 0;
	return read_all && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* Each pin a split's base omits as its raw default changes no parsed value, for generate and serve; every omitted
 * key is one this test reads. */
static bool raw_default_cases(void)
{
	size_t count = 0;
	const struct axis_base *const bases = axis_bases_entry(&count);
	bool passed = count == TEST_SPLITS;
	for (size_t entry = 0; entry < count; entry++) {
		char *const pins = strdup(bases[entry].raw_defaults);
		char *save = NULL;
		passed = passed && pins != NULL;
		for (char *pin = pins == NULL ? NULL :
						strtok_r(pins, "\n", &save);
		     pin != NULL; pin = strtok_r(NULL, "\n", &save)) {
			const size_t key_bytes = strcspn(pin, "=");
			bool known =
				strncmp(pin, "--numerics", key_bytes) == 0 ||
				strncmp(pin, "--cmp_order", key_bytes) == 0;
			for (size_t index = 0;
			     !known &&
			     index + RAW_DEFAULT_ENUMS < RAW_DEFAULT_VALUES;
			     index++)
				known = strlen(raw_default_numbers[index].key) ==
						key_bytes &&
					strncmp(pin,
						raw_default_numbers[index].key,
						key_bytes) == 0;
			for (unsigned serving = 0; serving < TEST_OPTION_ORDERS;
			     serving++) {
				uint64_t raw[RAW_DEFAULT_VALUES],
					pinned[RAW_DEFAULT_VALUES];
				const bool same =
					known &&
					raw_default_parse(
						bases[entry].gpu_split, NULL,
						serving != 0, raw) &&
					raw_default_parse(
						bases[entry].gpu_split, pin,
						serving != 0, pinned) &&
					memcmp(raw, pinned, sizeof(raw)) == 0;
				axis_cases_run++;
				if (!same)
					(void)fprintf(
						stderr,
						"raw default %s changes the parse on %s (%s)\n",
						pin, bases[entry].gpu_split,
						serving ? "serve" : "generate");
				passed = passed && same;
			}
		}
		free(pins);
	}
	return passed;
}

/* Default step I/O falls back to per-row gathers when its flight cannot start; an explicit one fails the
 * start. Without a disk store engram_steps_start refuses, as a host that refuses io_uring does. */
static bool engram_fallback_cases(void)
{
	const pid_t child = fork();
	if (child == 0) {
		engram_disk = NULL;
		engram_step_io = 1;
		engram_step_io_default = true;
		const bool fell_back =
			engram_steps_start_or_fall_back() == STATUS_OK &&
			engram_step_io == 0 && engram_steps == NULL;
		engram_step_io = 1;
		engram_step_io_default = false;
		const bool refused = engram_steps_start_or_fall_back() ==
					     STATUS_INVALID_ARGUMENT &&
				     engram_step_io == 1;
		_exit(fell_back && refused ? 0 : 1);
	}
	int status = 0;
	axis_cases_run++;
	return child > 0 && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* The pack's header at the start of its bytes (the pack writer aligns it). */
static const void *pack_bytes_header(const unsigned char *bytes)
{
	return bytes;
}

/* In a child: the test pack in three files, opened as cli_engram.c opens a disk store, with its engram attached. The
 * files are in a folder of their own under TMPDIR, else /var/tmp (a disk where /tmp is a tmpfs, as on Debian),
 * whatever the working directory is; the step I/O does not start on a tmpfs, so a store there is refused by name. */
static bool engram_store_open(char paths[TEST_STEP_COPIES][TEST_PATH_BYTES],
			      char *directory, size_t directory_bytes)
{
	unsigned char *bytes = NULL;
	struct engram_record *memory_engram = NULL;
	if (test_engram_pack_open(&bytes, &memory_engram) != STATUS_OK)
		return false;
	const uint64_t pack_bytes =
		((const struct pack_header *)pack_bytes_header(bytes))
			->file_byte_count;
	const char *const temporary = getenv("TMPDIR");
	const int length = snprintf(directory, directory_bytes,
				    "%s/anemone-startup-axes-XXXXXX",
				    temporary != NULL ? temporary : "/var/tmp");
	struct statfs file_system;
	const bool made = length > 0 && (size_t)length < directory_bytes &&
			  mkdtemp(directory) != NULL;
	if (!made)
		directory[0] = '\0'; /* no folder of its own: none to remove */
	bool written = made && statfs(directory, &file_system) == 0;
	if (written && file_system.f_type == TMPFS_MAGIC) {
		(void)fprintf(
			stderr,
			"startup_axes_test: the Engram store %s is on a tmpfs, where the step I/O does not start: set "
			"TMPDIR to a folder on a disk\n",
			directory);
		written = false;
	}
	const char *names[TEST_STEP_COPIES];
	for (uint32_t copy = 0; written && copy < TEST_STEP_COPIES; copy++) {
		(void)snprintf(paths[copy], TEST_PATH_BYTES,
			       "%s/copy%u.anemone", directory, copy);
		names[copy] = paths[copy];
		const int descriptor = open(
			paths[copy], O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
			S_IRUSR | S_IWUSR);
		written = descriptor >= 0 &&
			  write(descriptor, bytes, (size_t)pack_bytes) ==
				  (ssize_t)pack_bytes;
		if (descriptor >= 0)
			(void)close(descriptor);
		else
			paths[copy][0] = '\0'; /* not made: not removed */
	}
	engram_close(memory_engram);
	free(bytes);
	result_status status =
		written ? storage_direct.reader_open(names, TEST_STEP_COPIES,
						     &reader) :
			  STATUS_INPUT_OUTPUT_ERROR;
	status = status == STATUS_OK ?
			 pack_open_entry(&storage_direct, reader, &pack) :
			 status;
	status = status == STATUS_OK ?
			 engram_open(&storage_direct, reader, pack, &engram) :
			 status;
	status = status == STATUS_OK ?
			 engram_disk_open(engram_description_of(engram), pack,
					  &storage_direct, reader, 0, 0, 1, 1,
					  &engram_disk) :
			 status;
	status = status == STATUS_OK ? engram_attach_disk(engram, engram_disk) :
				       status;
	return status == STATUS_OK;
}

/* Deny setup in this child only. A refusal of both methods leaves the
 * default on per-row reads. An explicit method must fail instead. */
static bool refuse_setup(unsigned number)
{
	struct sock_filter instructions[] = {
		BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
			 offsetof(struct seccomp_data, nr)),
		BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, number, 0, 1),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
		BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
	};
	struct sock_fprog filter = { .len = sizeof(instructions) /
					    sizeof(instructions[0]),
				     .filter = instructions };
	return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
	       prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter) == 0;
}

static bool engram_steps_start_cases(bool refuse_both)
{
	const pid_t child = fork();
	if (child == 0) {
		/* empty until made: the cleanup below removes only what was made */
		char paths[TEST_STEP_COPIES][TEST_PATH_BYTES] = { { 0 } },
		     directory[TEST_DIRECTORY_BYTES] = { 0 };
		bool passed =
			engram_store_open(paths, directory, sizeof(directory));
		engram_io_threads = 1;
		engram_io_pin = 0;
		engram_step_io = 1;
		engram_step_io_default = true;
		passed = passed && refuse_setup(SYS_io_uring_setup);
		engram_io_method = 1u;
		passed = passed &&
			 engram_steps_start_or_fall_back() ==
				 STATUS_UNSUPPORTED &&
			 !engram_steps;
		engram_io_method = 0;
		if (refuse_both) {
			engram_step_io_default = false;
			passed = passed && refuse_setup(SYS_io_setup) &&
				 engram_steps_start_or_fall_back() ==
					 STATUS_UNSUPPORTED &&
				 !engram_steps;
			engram_step_io_default = true;
			passed = passed &&
				 engram_steps_start_or_fall_back() ==
					 STATUS_OK &&
				 !engram_steps && !engram_step_io;
		} else {
#if CHECKING_HOOKS_ENABLED
			engram_io_method = STORAGE_FLIGHT_AIO + 1u;
			passed = passed &&
				 fault_arm("storage_flight_ring", 1) &&
				 engram_steps_start_or_fall_back() ==
					 STATUS_UNSUPPORTED &&
				 fault_disarm() != 0;
			engram_io_method = 0;
#endif
			passed = passed &&
				 engram_steps_start_or_fall_back() ==
					 STATUS_OK &&
				 engram_step_io == 1 && engram_steps;
			const uint64_t limit =
				passed ? storage_flight_read_limit(
						 engram_steps_flight(
							 engram_steps)) :
					 UINT64_MAX;
			passed = passed &&
				 limit <= CARD_WAIT_LIMIT_NANOSECONDS /
						  (TEST_STEP_WAIT_SHARE *
						   ((uint64_t)TEST_STEP_COPIES +
						    1u)) &&
				 limit != 0;
			/* a serve's driver and its decode lane's, each at the deepest pipeline, and no record more */
			struct engram_step
				*records[STEP_SERVE_ENGRAM_RECORDS] = { NULL };
			struct engram_step *beyond = NULL;
			for (uint32_t record = 0;
			     record < STEP_BOTH_DRIVERS_ENGRAM_RECORDS &&
			     passed;
			     record++)
				passed = engram_step_create(engram_steps,
							    &records[record]) ==
					 STATUS_OK;
			passed = passed &&
				 engram_step_create(engram_steps, &beyond) ==
					 STATUS_BUSY_VALUE;
			for (uint32_t record = 0;
			     record < STEP_SERVE_ENGRAM_RECORDS; record++)
				passed = engram_step_destroy(records[record]) &&
					 passed;
		}
		engram_close(engram);
		engram_steps_close(engram_steps);
		engram_disk_close(engram_disk);
		pack_close(pack);
		storage_direct.reader_close(reader);
		for (uint32_t copy = 0; copy < TEST_STEP_COPIES; copy++)
			if (paths[copy][0] != '\0')
				(void)unlink(paths[copy]);
		if (directory[0] != '\0')
			(void)rmdir(directory);
		_exit(passed ? 0 : 1);
	}
	int status = 0;
	axis_cases_run++;
	return child > 0 && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

/* Exact on TP4_EXL3 (owner, 6 Nov: the same shaping and strictness, not official-exact): the exact-shaping set is
 * inserted, never the THIN base's relaxed numerics or BF16 wire; startup names it; a conflicting override refuses. */
#define TEST_EXL3_EXACT_CLASS \
	"axes class=exact shaping on quantized weights (not official-exact)\n"

static bool exl3_exact_case(bool serving, const char *override)
{
	char program[] = "anemone", generate[] = "generate", serve[] = "serve",
	     placement[] = "--placement=tp4_exl3",
	     exactness[] = "--exactness=exact", messages[] = "messages",
	     tables[] = "tables", weights[] = "weights",
	     extra[TEST_OPTION_BYTES];
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serving ?
								     serve :
								     generate };
	int count = TEST_OPTION_START;
	arguments[count++] = placement;
	arguments[count++] = exactness;
	if (override != NULL) {
		(void)snprintf(extra, sizeof(extra), "%s", override);
		arguments[count++] = extra;
	}
	if (!serving)
		arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	size_t rows = 0;
	const struct axis_choice *const all = axis_choices_entry(&rows);
	const struct axis_test_case test = {
		.choice = find_choice(all, rows, "balanced", "exact", "single",
				      "balanced", "tp4_exl3"),
		.command = serving ? "serve" : "generate"
	};
	struct axis_arguments_record expanded = { 0 };
	const bool expanded_ok = test.choice != NULL &&
				 axis_expand(count, arguments, &expanded);
	bool passed = expanded_ok == (override == NULL);
	if (expanded_ok) {
		char *log_text = NULL;
		size_t log_bytes = 0;
		FILE *log = open_memstream(&log_text, &log_bytes);
		if (log != NULL)
			axis_log(&expanded, log);
		passed = passed && log != NULL && fclose(log) == 0 &&
			 log_text != NULL &&
			 strstr(log_text, TEST_EXL3_EXACT_CLASS) != NULL &&
			 strstr(log_text, "relaxed") == NULL &&
			 expanded.choice == test.choice &&
			 declared_settings_match(&test, &expanded, count,
						 arguments) &&
			 parse_arguments(expanded.count, expanded.values) &&
			 ordinary_tuple_geometry(test.choice, test.command);
		free(log_text);
	}
	axis_arguments_free(&expanded);
	return passed;
}

static bool exl3_exact_cases(void)
{
	static const char *const overrides[] = { NULL, "--numerics=relaxed",
						 "--tp_wire_bf16=1" };
	bool passed = true;
	for (size_t index = 0; index < sizeof(overrides) / sizeof(overrides[0]);
	     index++)
		for (unsigned serving = 0; serving < TEST_OPTION_ORDERS;
		     serving++) {
			axis_cases_run++;
			const pid_t child = fork();
			if (child == 0)
				_exit(exl3_exact_case(serving != 0,
						      overrides[index]) ?
					      0 :
					      1);
			int status = 0;
			const bool accepted =
				child > 0 &&
				waitpid(child, &status, 0) == child &&
				WIFEXITED(status) && WEXITSTATUS(status) == 0;
			if (!accepted)
				(void)fprintf(
					stderr,
					"failed EXL3 exact case %s (%s)\n",
					overrides[index] != NULL ?
						overrides[index] :
						"the set",
					serving != 0 ? "serve" : "generate");
			passed = accepted && passed;
		}
	return passed;
}

/* Stage 3, the owner's balanced rule on the TP splits (tensor_plan_fit in cli_fit.c): each split's serve without an
 * axis flag parses --session_slots=max at SESSION_SLOTS_MAX_PARSED with 1M context, and its TP plan on the tables pack
 * (ds41f_test_pack.h) is made at the most sessions the cards hold: cards with room for TEST_TP_FIT_SESSIONS sessions'
 * arenas and no more resolve to that count, cards of TEST_TP_FIT_ROOMY_BYTES to SERVING_SLOTS_MOST, cards a
 * byte short of one session refuse at one with STATUS_OUT_OF_MEMORY, and an explicit count is never retried. */
#define TEST_TP_FIT_SESSIONS 3u
#define TEST_TP_FIT_SAVINGS 2u
#define TEST_TP_FIT_ROOMY_BYTES (1ull << 42u)
/* production's free memory per card (ds41f_placement_test.c): a CMP 170HX, the RTX PRO 6000 */
#define TEST_PRODUCTION_CMP_FREE_MIB 64512u
#define TEST_PRODUCTION_PRO_FREE_MIB 96608u

struct tensor_fit_split {
	const char *placement;
	enum ds41f_test_model_v41_change_kind pack_kind;
	uint32_t cards;
	bool pro_last; /* the last card is the native RTX PRO (TP4_PRO); else every card is a CMP */
	/* 0 for what else the fit takes from the cards where they have no room: the embedding, which it moves to host
	 * memory, and the pooled layers' keys, which it shares (NULL: the split has no such options) */
	const char *savings_off[TEST_TP_FIT_SAVINGS];
};

/* Every card's room: free bytes, with the backend's reserve and the kept-free bytes beside them. */
static void tensor_fit_room(const struct tensor_fit_split *split,
			    const uint64_t *free_bytes)
{
	for (uint32_t card = 0; card < split->cards; card++) {
		descriptions[card] = (struct card_description_record){
			.arithmetic_class =
				split->pro_last && card + 1u == split->cards ?
					ARITHMETIC_CLASS_SM_120_NATIVE :
					ARITHMETIC_CLASS_SM_80,
			.memory_total_bytes = TEST_TP_FIT_ROOMY_BYTES,
			.memory_free_bytes = free_bytes[card],
			.memory_reserved_bytes =
				BACKEND_CUDA_MEMORY_RESERVED_BYTES
		};
	}
}

static void tensor_fit_release(void)
{
	model_tensor()->destroy(tensor_model);
	tensor_model = NULL;
	plan = NULL;
}

/* One fit at the given rooms from the given sessions: its status, the count it ended at, each card's arena. */
MUST_CHECK static result_status tensor_fit(const struct tensor_fit_split *split,
					   const uint64_t *free_bytes,
					   uint32_t sessions,
					   uint32_t *card_of_unit,
					   uint32_t *ended, uint64_t *arenas)
{
	tensor_fit_room(split, free_bytes);
	struct program_limits limits = options_limits();
	limits.session_capacity = sessions;
	const result_status status = tensor_plan_fit(
		&limits, (uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB,
		card_of_unit, UINT32_MAX); /* the memory fit alone */
	*ended = limits.session_capacity;
	const struct ds41f_tp2_model *const split_model =
		(const void *)tensor_model;
	for (uint32_t card = 0; card < split->cards; card++)
		arenas[card] = status == STATUS_OK ?
				       split_model->stages[card]
					       ->model->cards[card]
					       .arena_byte_count :
				       0u;
	tensor_fit_release();
	return status;
}

static bool tensor_fit_case(const struct tensor_fit_split *split)
{
	char program[] = "anemone", serve[] = "serve",
	     placement[TEST_PLACEMENT_BYTES], tables[] = "tables",
	     weights[] = "weights";
	(void)snprintf(placement, sizeof(placement), "%s", split->placement);
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
	int count = TEST_OPTION_START;
	arguments[count++] = placement;
	char savings_off[TEST_TP_FIT_SAVINGS][TEST_OPTION_BYTES] = { "" };
	for (uint32_t saving = 0;
	     saving < TEST_TP_FIT_SAVINGS && split->savings_off[saving] != NULL;
	     saving++) {
		(void)snprintf(savings_off[saving], TEST_OPTION_BYTES, "%s",
			       split->savings_off[saving]);
		arguments[count++] = savings_off[saving];
	}
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	bool passed = axis_expand(count, arguments, &expanded) &&
		      parse_arguments(expanded.count, expanded.values) &&
		      session_slots_max &&
		      session_slots == SESSION_SLOTS_MAX_PARSED &&
		      context_tokens == TEST_OWNER_CONTEXT_TOKENS;
	card_count = split->cards;
	const struct ds41f_test_model_v41_change change = {
		.kind = split->pack_kind
	};
	passed = passed &&
		 ds41f_test_model_v41_draft_pack_open(change, &pack) ==
			 STATUS_OK;
	uint32_t *const card_of_unit =
		passed ? calloc(pack_header_of(pack)->unit_count,
				sizeof(*card_of_unit)) :
			 NULL;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	uint64_t roomy[BACKEND_MAXIMUM_CARDS],
		room[BACKEND_MAXIMUM_CARDS] = { 0 }, one[BACKEND_MAXIMUM_CARDS],
		fitted[BACKEND_MAXIMUM_CARDS], more[BACKEND_MAXIMUM_CARDS],
		arenas[BACKEND_MAXIMUM_CARDS];
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		roomy[card] = TEST_TP_FIT_ROOMY_BYTES;
	uint32_t ended = 0;
	passed = passed && card_of_unit != NULL;
	/* Each card's arena at one session, at the fixture's count and at one more, on cards that hold them all. */
	session_slots_max = false;
	passed = passed &&
		 tensor_fit(split, roomy, 1u, card_of_unit, &ended, one) ==
			 STATUS_OK &&
		 tensor_fit(split, roomy, TEST_TP_FIT_SESSIONS, card_of_unit,
			    &ended, fitted) == STATUS_OK &&
		 tensor_fit(split, roomy, TEST_TP_FIT_SESSIONS + 1u,
			    card_of_unit, &ended, more) == STATUS_OK;
	bool grows = false;
	for (uint32_t card = 0; passed && card < split->cards; card++) {
		grows = grows || more[card] > fitted[card];
		room[card] = fitted[card] + BACKEND_CUDA_MEMORY_RESERVED_BYTES +
			     kept;
	}
	passed = passed && grows;
	/* An explicit count is made once: one session more than the room holds is refused as it is. */
	passed = passed &&
		 tensor_fit(split, room, TEST_TP_FIT_SESSIONS + 1u,
			    card_of_unit, &ended,
			    arenas) == STATUS_OUT_OF_MEMORY &&
		 ended == TEST_TP_FIT_SESSIONS + 1u;
	/* max: the room's count, every session on cards that hold them all, and none a byte short of one session. */
	session_slots_max = true;
	passed = passed &&
		 tensor_fit(split, room, SERVING_SLOTS_MOST, card_of_unit,
			    &ended, arenas) == STATUS_OK &&
		 ended == TEST_TP_FIT_SESSIONS &&
		 memcmp(arenas, fitted, split->cards * sizeof(arenas[0])) == 0;
	passed = passed &&
		 tensor_fit(split, roomy, SERVING_SLOTS_MOST, card_of_unit,
			    &ended, arenas) == STATUS_OK &&
		 ended == SERVING_SLOTS_MOST;
	for (uint32_t card = 0; passed && card < split->cards; card++)
		room[card] =
			card == 0u ?
				one[card] + BACKEND_CUDA_MEMORY_RESERVED_BYTES +
					kept - 1u :
				TEST_TP_FIT_ROOMY_BYTES;
	passed = passed &&
		 tensor_fit(split, room, SERVING_SLOTS_MOST, card_of_unit,
			    &ended, arenas) == STATUS_OUT_OF_MEMORY &&
		 ended == 1u;
	/* The second run of a serve whose count is given then takes that session: the embedding goes to the host's
	 * memory. max takes none. */
	if (passed && split->savings_off[0] != NULL) {
		ds41f_tp_embedding_in_host = DS41F_SAVING_FITTED;
		passed = tensor_fit(split, room, 1u, card_of_unit, &ended,
				    arenas) == STATUS_OUT_OF_MEMORY;
		session_slots_max = false;
		session_savings = true;
		passed = passed &&
			 tensor_fit(split, room, 1u, card_of_unit, &ended,
				    arenas) == STATUS_OK &&
			 arenas[0] < one[0];
		session_slots_max = true;
		session_savings = false;
	}
	/* What max resolves to at production's free memory: recorded, not asserted (only a GPU boot measures it). */
	for (uint32_t card = 0; passed && card < split->cards; card++)
		room[card] =
			(uint64_t)(split->pro_last &&
						   card + 1u == split->cards ?
					   TEST_PRODUCTION_PRO_FREE_MIB :
					   TEST_PRODUCTION_CMP_FREE_MIB) *
			BYTES_PER_MIB;
	const result_status production =
		passed ? tensor_fit(split, room, SERVING_SLOTS_MOST,
				    card_of_unit, &ended, arenas) :
			 STATUS_INVALID_ARGUMENT;
	if (passed)
		(void)printf("TP session fit: %s serve at production's free "
			     "memory: %s, max -> %" PRIu32 " of %" PRIu32
			     " tokens\n",
			     split->placement, status_text(production),
			     production == STATUS_OK ? ended : 0u,
			     context_tokens);
	(void)fflush(stdout);
	free(card_of_unit);
	pack_close(pack);
	pack = NULL;
	axis_arguments_free(&expanded);
	return passed;
}

static bool tensor_fit_cases(void)
{
	static const struct tensor_fit_split splits[] = {
		{ "--placement=tp4_pro",
		  DS41F_TEST_MODEL_V41_CHANGE_NONE,
		  DS41F_TP2_PROGRAM_CARDS,
		  true,
		  { NULL } },
		{ "--placement=tp4_exl3",
		  DS41F_TEST_MODEL_V41_CHANGE_EXL3,
		  DS41F_TP4_RANKS,
		  false,
		  { "--tp_embedding_in_host=0", "--tp_index_key_shares=0" } }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(splits) / sizeof(splits[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(tensor_fit_case(&splits[index]) ? 0 : 1);
		int status = 0;
		const bool fitted =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!fitted)
			(void)fprintf(stderr,
				      "failed TP session fit: %s serve\n",
				      splits[index].placement);
		passed = fitted && passed;
	}
	return passed;
}

/* A raw TP4_PRO serve of several slots (serve's default max) with the device draft and no depth takes
 * depth 2, so a default never turns a working serve into a refusal; an explicit depth 1 keeps today's refusal, one
 * slot keeps depth 1, and an explicit depth stays. */
struct raw_tp_depth_test {
	const char *given; /* NULL: neither depth nor slots given */
	bool parse_expected, defaulted;
	uint32_t depth;
};

static bool raw_tp_depth_case(const struct raw_tp_depth_test *test)
{
	char program[] = "anemone", serve[] = "serve", off[] = TEST_AXES_OFF,
	     placement[] = "--placement=tp4_pro", draft[] = "--speculative=2",
	     rows[] = "--rows=8", tables[] = "tables", weights[] = "weights",
	     given[TEST_OPTION_BYTES] = "";
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
	int count = TEST_OPTION_START;
	char *const raw_words[] = { off, placement, draft, rows };
	for (size_t index = 0; index < sizeof(raw_words) / sizeof(raw_words[0]);
	     index++)
		arguments[count++] = raw_words[index];
	if (test->given != NULL) {
		(void)snprintf(given, sizeof(given), "%s", test->given);
		arguments[count++] = given;
	}
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	bool passed = axis_expand(count, arguments, &expanded);
	const bool parsed = passed &&
			    parse_arguments(expanded.count, expanded.values);
	passed = passed && parsed == test->parse_expected &&
		 (!parsed || (execution_placement == GPU_SPLIT_TP4_PRO &&
			      pipeline_steps == test->depth &&
			      pipeline_steps_defaulted == test->defaulted &&
			      (test->given != NULL || session_slots_max)));
	axis_arguments_free(&expanded);
	return passed;
}

/* The 1 Dec 2026 fix: on the 5-6 Nov donor decode PP5's v0.0.9 draft set (block 7, 7 positions, session acceptance
 * 6) in the base cost structured output 7-9 % and TP4_EXL3 BATCH's shortest-remaining prefill order on serve 11 % of
 * C8 (round-robin order held short prompts behind a long prefill). Since v0.0.15 a no-axis PP5 serve parses block 7
 * by the rate policy at checkpoint 1214's costs, without session acceptance, and so does focus=decode; the former
 * draft (block 5, acceptance 6: D56) stays explicit knobs; TP4_EXL3 --concurrency=multiple at 8 slots parses BATCH
 * with prefill order 3, shortest first with concurrent short tails (prefill_first and the decode-row cap
 * unchanged). BATCH's measured step prices (ds41f_batch_menu) go with its set at no rotation and at
 * TP4_FITQ's rotation by layer, not with another rotation. Each parse in a child. */
struct fix_1dec_test {
	const char *name;
	const char *words[TEST_FIX_WORDS];
	uint32_t block, positions, acceptance, order;
	bool batch, priced;
};

static bool fix_1dec_case(const struct fix_1dec_test *test)
{
	char program[] = "anemone", serve[] = "serve", tables[] = "tables",
	     weights[] = "weights";
	char words[TEST_FIX_WORDS][TEST_FIX_WORD_BYTES];
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
	int count = TEST_OPTION_START;
	for (size_t index = 0; index < TEST_FIX_WORDS && test->words[index];
	     index++) {
		(void)snprintf(words[index], sizeof(words[index]), "%s",
			       test->words[index]);
		arguments[count++] = words[index];
	}
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	if (!axis_expand(count, arguments, &expanded) ||
	    !parse_arguments(expanded.count, expanded.values))
		return false;
	return draft_block == test->block &&
	       draft_positions == test->positions &&
	       draft_session_acceptance == test->acceptance &&
	       prefill_order == test->order &&
	       (batch_rows[0] != 0u) == test->batch &&
	       (memcmp(batch_step_us,
		       ds41f_batch_menus[DS41F_MENU_MAPS].step_us,
		       sizeof(batch_step_us)) == 0) == test->priced &&
	       (!test->batch ||
		(prefill_first == 1u &&
		 prefill_decode_rows == PREFILL_DECODE_DEFAULT_ROWS));
}

static bool fix_1dec_cases(void)
{
	static const struct fix_1dec_test tests[] = {
		{ "pp5 no axis",
		  { "--placement=pp5" },
		  TEST_PP5_DRAFT_BLOCK,
		  TEST_PP5_DRAFT_BLOCK,
		  0u,
		  0u,
		  false,
		  false },
		{ "pp5 focus=decode",
		  { "--placement=pp5", "--focus=decode" },
		  TEST_PP5_DRAFT_BLOCK,
		  TEST_PP5_DRAFT_BLOCK,
		  0u,
		  0u,
		  false,
		  false },
		{ "pp5 the former draft given",
		  { "--placement=pp5", "--draft_block=5", "--draft_positions=5",
		    "--draft_policy=1", "--draft_session_acceptance=6" },
		  5u,
		  5u,
		  TEST_DECODE_SESSION_ACCEPTANCE,
		  0u,
		  false,
		  false },
		{ "tp4_exl3 multiple at 8 slots",
		  { "--placement=tp4_exl3", "--context_tokens=65536",
		    "--session_slots=8", "--concurrency=multiple" },
		  5u,
		  5u,
		  0u,
		  PREFILL_ORDER_SHORT_ROWS,
		  true,
		  true },
		{ "tp4_fitq multiple, its rotation by layer",
		  { "--placement=tp4_fitq", "--context_tokens=65536",
		    "--session_slots=8", "--concurrency=multiple" },
		  5u,
		  5u,
		  0u,
		  PREFILL_ORDER_SHORT_ROWS,
		  true,
		  true },
		{ "tp4_fitq multiple, no rotation",
		  { "--placement=tp4_fitq", "--context_tokens=65536",
		    "--session_slots=8", "--concurrency=multiple",
		    "--exl3_expert_rotation=0" },
		  5u,
		  5u,
		  0u,
		  PREFILL_ORDER_SHORT_ROWS,
		  true,
		  true },
		{ "tp4_fitq multiple, the four-way rotation",
		  { "--placement=tp4_fitq", "--context_tokens=65536",
		    "--session_slots=8", "--concurrency=multiple",
		    "--exl3_expert_rotation=1" },
		  5u,
		  5u,
		  0u,
		  PREFILL_ORDER_SHORT_ROWS,
		  true,
		  false }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(tests) / sizeof(tests[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(fix_1dec_case(&tests[index]) ? 0 : 1);
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(stderr, "failed 1 Dec fix case: %s\n",
				      tests[index].name);
		passed = case_passed && passed;
	}
	return passed;
}

static bool raw_tp_depth_cases(void)
{
	static const struct raw_tp_depth_test tests[] = {
		{ NULL, true, true, DS41F_TP_MULTI_PIPELINE_STEPS },
		{ "--pipeline_steps=1", false, false, 1u },
		{ "--session_slots=1", true, false, 1u },
		{ "--pipeline_steps=3", true, false, 3u },
		/* the decode lane is the pipeline splits' */
		{ "--decode_lane=1", false, false, 0u },
		{ "--decode_lane=0", true, true, DS41F_TP_MULTI_PIPELINE_STEPS }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(tests) / sizeof(tests[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(raw_tp_depth_case(&tests[index]) ? 0 : 1);
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(stderr, "failed raw TP depth: %s\n",
				      tests[index].given != NULL ?
					      tests[index].given :
					      "(no depth, no slots)");
		passed = case_passed && passed;
	}
	return passed;
}

/* A serve whose --session_slots=max resolves to one session (TP4_EXL3 at the default 1M)
 * runs what an explicit --session_slots=1 runs. Each split's no-axis serve and its --axes=off serve with the device
 * draft parse at max, take single_session_defaults as the fit does, and give every value these name as the same
 * command with --session_slots=1 does (each parse in a child, through a pipe). */
#define TEST_SESSION_VALUES 24u
static bool session_values_parse(const char *split, bool axes_off,
				 bool slots_one,
				 uint64_t values[TEST_SESSION_VALUES])
{
	int channel[TEST_PIPE_ENDS];
	if (pipe(channel) != 0)
		return false;
	const pid_t child = fork();
	if (child == 0) {
		(void)close(channel[0]);
		char program[] = "anemone", serve[] = "serve",
		     off[] = TEST_AXES_OFF, draft[] = "--speculative=2",
		     rows[] = "--rows=8", one[] = "--session_slots=1",
		     tables[] = "tables", weights[] = "weights",
		     placement[TEST_PLACEMENT_BYTES];
		(void)snprintf(placement, sizeof(placement), "--placement=%s",
			       split);
		char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
		int count = TEST_OPTION_START;
		if (axes_off)
			arguments[count++] = off;
		arguments[count++] = placement;
		if (axes_off) {
			arguments[count++] = draft;
			arguments[count++] = rows;
		}
		if (slots_one)
			arguments[count++] = one;
		arguments[count++] = tables;
		arguments[count++] = weights;
		struct axis_arguments_record expanded = { 0 };
		bool good = axis_expand(count, arguments, &expanded) &&
			    parse_arguments(expanded.count, expanded.values) &&
			    session_slots_max == !slots_one &&
			    session_slots ==
				    (slots_one ? 1u : SESSION_SLOTS_MAX_PARSED);
		if (good && !slots_one) {
			good = single_session_defaults(NULL, NULL) == NULL;
			session_slots = 1u; /* what the fit sets */
		}
		const uint64_t parsed[TEST_SESSION_VALUES] = {
			session_slots,
			pipeline_steps,
			pipeline_steps_defaulted,
			draft_policy.depth_policy,
			draft_policy.base_us,
			draft_policy.tail_us,
			draft_policy.row_us,
			draft_learned_acceptance,
			draft_session_acceptance,
			context_tokens,
			speculative,
			draft_positions,
			draft_block,
			step_rows[0],
			wide_rows,
			batch_rows[0],
			batch_step_us[0],
			prefill_decode_rows,
			prefill_decode_rounds,
			prefill_decode_waiters,
			prefill_order,
			prefill_first,
			(uint64_t)numerics,
			(uint64_t)cmp_order
		};
		_exit(good && write(channel[1], parsed, sizeof(parsed)) ==
					      (ssize_t)sizeof(parsed) ?
			      0 :
			      1);
	}
	(void)close(channel[1]);
	const bool read_all =
		child > 0 &&
		read(channel[0], values,
		     TEST_SESSION_VALUES * sizeof(values[0])) ==
			(ssize_t)(TEST_SESSION_VALUES * sizeof(values[0]));
	(void)close(channel[0]);
	int status = 0;
	return read_all && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool single_session_cases(void)
{
	bool passed = true;
	for (size_t split = 0; split < TEST_SPLITS; split++)
		for (unsigned off = 0; off < TEST_OPTION_ORDERS; off++) {
			uint64_t fitted[TEST_SESSION_VALUES],
				given[TEST_SESSION_VALUES];
			const bool same =
				session_values_parse(split_names[split],
						     off != 0, false, fitted) &&
				session_values_parse(split_names[split],
						     off != 0, true, given) &&
				memcmp(fitted, given, sizeof(fitted)) == 0;
			axis_cases_run++;
			if (!same)
				(void)fprintf(
					stderr,
					"failed single session: %s serve%s at max -> 1 is not --session_slots=1\n",
					split_names[split],
					off != 0 ? " " TEST_AXES_OFF : "");
			passed = same && passed;
		}
	return passed;
}

/* One session folder whether one slot or two are served (folder2, 21 Dec 2026: TP4_FITQ's folder parted at one and two
 * slots on --prefill_prompt_chunks alone). Each split's serve, with its axes and with --axes=off and the device draft,
 * builds the identity its options give a session folder at --session_slots=1 and at 2 (cli_run.c's model_knobs_salt, on
 * a TP split or with --cmp_order=relaxed its step_forms_salt, and the engine's prompt chunk term), each parse in a
 * child through a pipe; the two are equal. */
static bool folder_identity_parse(const char *split, bool axes_off,
				  const char *word, uint32_t slots,
				  uint64_t *identity)
{
	int channel[TEST_PIPE_ENDS];
	if (pipe(channel) != 0)
		return false;
	const pid_t child = fork();
	if (child == 0) {
		(void)close(channel[0]);
		char program[] = "anemone", serve[] = "serve",
		     off[] = TEST_AXES_OFF, draft[] = "--speculative=2",
		     rows[] = "--rows=8", tables[] = "tables",
		     weights[] = "weights", placement[TEST_PLACEMENT_BYTES],
		     slot_count[TEST_PLACEMENT_BYTES],
		     given[TEST_PLACEMENT_BYTES];
		(void)snprintf(given, sizeof(given), "%s",
			       word != NULL ? word : "");
		(void)snprintf(placement, sizeof(placement), "--placement=%s",
			       split);
		(void)snprintf(slot_count, sizeof(slot_count),
			       "--session_slots=%" PRIu32, slots);
		char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
		int count = TEST_OPTION_START;
		if (axes_off)
			arguments[count++] = off;
		arguments[count++] = placement;
		if (axes_off) {
			arguments[count++] = draft;
			arguments[count++] = rows;
		}
		arguments[count++] = slot_count;
		if (word != NULL)
			arguments[count++] = given;
		arguments[count++] = tables;
		arguments[count++] = weights;
		struct axis_arguments_record expanded = { 0 };
		const bool good =
			axis_expand(count, arguments, &expanded) &&
			parse_arguments(expanded.count, expanded.values) &&
			session_slots == slots;
		const uint64_t knobs = model_knobs_salt(0);
		const uint64_t built =
			(cmp_order == CMP_ORDER_RELAXED ||
					 tensor_placement_selected() ?
				 step_forms_salt(knobs) :
				 knobs) ^
			engine_prompt_chunks_identity(prefill_prompt_chunks);
		_exit(good && write(channel[1], &built, sizeof(built)) ==
					      (ssize_t)sizeof(built) ?
			      0 :
			      1);
	}
	(void)close(channel[1]);
	const bool read_all = child > 0 &&
			      read(channel[0], identity, sizeof(*identity)) ==
				      (ssize_t)sizeof(*identity);
	(void)close(channel[0]);
	int status = 0;
	return read_all && waitpid(child, &status, 0) == child &&
	       WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool folder_identity_cases(void)
{
	bool passed = true;
	for (size_t split = 0; split < TEST_SPLITS; split++)
		for (unsigned off = 0; off < TEST_OPTION_ORDERS; off++) {
			uint64_t one = 0, two = 0;
			const bool same =
				folder_identity_parse(split_names[split],
						      off != 0, NULL, 1u,
						      &one) &&
				folder_identity_parse(split_names[split],
						      off != 0, NULL,
						      TEST_FOLDER_SLOTS,
						      &two) &&
				one == two;
			axis_cases_run++;
			if (!same)
				(void)fprintf(
					stderr,
					"failed folder identity: %s serve%s at 1 and %u slots: %016" PRIx64
					" and %016" PRIx64 "\n",
					split_names[split],
					off != 0 ? " " TEST_AXES_OFF : "",
					TEST_FOLDER_SLOTS, one, two);
			passed = same && passed;
		}
	return passed;
}

/* TP4_FITQ's session folder under a knob: one that changes the prefill's bits takes another (a start with it finds no
 * session saved without it and reads the prompt again), today's value given by hand keeps the default's. The words that
 * take the lane stream or the shared operand rows away read prompts in FP16, so theirs is --fitq_prefill_form=0's. */
static bool folder_knob_cases(void)
{
	static const struct {
		const char *word;
		bool fp16; /* --fitq_prefill_form=0's folder, else the default's */
	} knobs[] = {
		{ "--fitq_prefill_form=0", true }, /* v0.0.16's folder */
		{ "--fitq_prefill_form=1", false },
		{ "--fitq_decode_k_order=0", true },
		{ "--fitq_decode_k_order=1", true },
		{ "--fitq_decode_k_order=2", true },
		{ "--fitq_decode_k_order=3", false },
		{ "--fitq_shared_operand_rows=0", true },
		{ "--fitq_shared_operand_rows=1", false },
		{ "--fitq_shared_operand_rows=2", false },
		/* where a card keeps the scales is no part of its bits */
		{ "--fitq_layer_input_scales=0", false },
		{ "--fitq_layer_input_scales=1", false },
	};
	uint64_t plain = 0, fp16 = 0;
	bool passed =
		folder_identity_parse("tp4_fitq", false, NULL, 1u, &plain) &&
		folder_identity_parse("tp4_fitq", false, knobs[0].word, 1u,
				      &fp16) &&
		plain != fp16;
	for (size_t index = 0; index < sizeof(knobs) / sizeof(knobs[0]);
	     index++) {
		uint64_t given = 0;
		const bool good = folder_identity_parse("tp4_fitq", false,
							knobs[index].word, 1u,
							&given) &&
				  given == (knobs[index].fp16 ? fp16 : plain);
		axis_cases_run++;
		if (!good)
			(void)fprintf(
				stderr,
				"failed folder identity: tp4_fitq serve %s: %016" PRIx64
				", without it %016" PRIx64
				", with FP16 prompts %016" PRIx64 "\n",
				knobs[index].word, given, plain, fp16);
		passed = good && passed;
	}
	return passed;
}

/* TP4_FITQ's prefill operands as a command resolves them: INT8 where the decode takes the lane stream and shared
 * operand rows, FP16 under a word that takes either away; an explicit --fitq_prefill_form=1 beside such a word is
 * refused at the start with the word it needs. */
#define TEST_FORM_WORDS 2u
struct prefill_form_case {
	const char *word[TEST_FORM_WORDS]; /* NULL: none */
	uint32_t form;
	const char *needs; /* in the refusal; NULL: the command starts */
};

/* one parse and its start's admission, in a child of its own: 0 as the case says */
static int prefill_form_child(const struct prefill_form_case *test)
{
	char program[] = "anemone", serve[] = "serve",
	     placement[] = "--placement=tp4_fitq", tables[] = "tables",
	     weights[] = "weights",
	     words[TEST_FORM_WORDS][TEST_PLACEMENT_BYTES];
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve, placement };
	int count = TEST_OPTION_START + 1;
	for (size_t word = 0; word < TEST_FORM_WORDS; word++)
		if (test->word[word] != NULL) {
			(void)snprintf(words[word], sizeof(words[word]), "%s",
				       test->word[word]);
			arguments[count++] = words[word];
		}
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	FILE *const diagnostic = tmpfile();
	if (diagnostic == NULL || !axis_expand(count, arguments, &expanded) ||
	    !parse_arguments(expanded.count, expanded.values) ||
	    ds41f_fitq_prefill_form != test->form ||
	    dup2(fileno(diagnostic), STDERR_FILENO) != STDERR_FILENO)
		return 1;
	const bool started = startup_placement_status() == PROGRAM_SUCCEEDED;
	(void)fflush(stderr);
	char text[TEST_LOG_CAPACITY] = "";
	const bool read = fseek(diagnostic, 0L, SEEK_SET) == 0 &&
			  fread(text, 1u, sizeof(text) - 1u, diagnostic) != 0;
	if (test->needs == NULL)
		return started ? 0 : 1;
	return !started && read &&
			       strstr(text, "--fitq_prefill_form=1") != NULL &&
			       strstr(text, test->needs) != NULL ?
		       0 :
		       1;
}

static bool prefill_form_cases(void)
{
	static const char given[] = "--fitq_prefill_form=1";
	static const struct prefill_form_case cases[] = {
		{ { NULL, NULL }, EXL3_TC_FORM_I8X2, NULL },
		{ { "--fitq_shared_operand_rows=1", NULL },
		  EXL3_TC_FORM_I8X2,
		  NULL },
		{ { "--fitq_shared_operand_rows=0", NULL },
		  EXL3_TC_FORM_F16,
		  NULL },
		{ { "--fitq_decode_k_order=2", NULL }, EXL3_TC_FORM_F16, NULL },
		/* these take lane tiles by themselves */
		{ { "--exl3_tc_form=0", NULL }, EXL3_TC_FORM_F16, NULL },
		{ { "--exl3_tc_form=2", NULL }, EXL3_TC_FORM_F16, NULL },
		{ { "--tp_wire_bf16=0", NULL }, EXL3_TC_FORM_F16, NULL },
		{ { "--exl3_tc_moe=0", NULL }, EXL3_TC_FORM_F16, NULL },
		{ { given, "--fitq_shared_operand_rows=1" },
		  EXL3_TC_FORM_I8X2,
		  NULL },
		{ { given, "--fitq_shared_operand_rows=0" },
		  EXL3_TC_FORM_I8X2,
		  "--fitq_shared_operand_rows=1 or 2" },
		{ { given, "--fitq_decode_k_order=0" },
		  EXL3_TC_FORM_I8X2,
		  "--fitq_decode_k_order=3" },
		{ { given, "--fitq_decode_k_order=1" },
		  EXL3_TC_FORM_I8X2,
		  "--fitq_decode_k_order=3" },
		{ { given, "--fitq_decode_k_order=2" },
		  EXL3_TC_FORM_I8X2,
		  "--fitq_decode_k_order=3" },
		{ { given, "--exl3_tc_form=0" },
		  EXL3_TC_FORM_I8X2,
		  "--exl3_tc_form=1" },
		{ { given, "--tp_wire_bf16=0" },
		  EXL3_TC_FORM_I8X2,
		  "--tp_wire_bf16=1" },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const pid_t child = fork();
		if (child == 0)
			_exit(prefill_form_child(&cases[index]));
		int status = 0;
		const bool good = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		axis_cases_run++;
		if (!good)
			(void)fprintf(
				stderr,
				"failed prefill form: tp4_fitq serve%s%s%s%s\n",
				cases[index].word[0] != NULL ? " " : "",
				cases[index].word[0] != NULL ?
					cases[index].word[0] :
					"",
				cases[index].word[1] != NULL ? " " : "",
				cases[index].word[1] != NULL ?
					cases[index].word[1] :
					"");
		passed = good && passed;
	}
	return passed;
}

/* --prefix_reuse_tokens by split (review of v0.0.16): PP5's and PP5_A4NX's bases reuse any kept prefix (0, v0.0.15's
 * behaviour: a short kept prefix keeps PP5's bits); the TP splits and --axes=off keep the raw default, the least wide
 * step's rows; a given value wins. Each parse in a child. */
#define TEST_GIVEN_REUSE_TOKENS 5u
#define TEST_GIVEN_REUSE_WORD "--prefix_reuse_tokens=5"
#define TEST_REUSE_FORMS \
	4u /* with the axes, --axes=off, each with the value given */
#define TEST_REUSE_AXES_OFF 1u /* a form's bit: --axes=off */
#define TEST_REUSE_GIVEN 2u /* a form's bit: the value given */
static bool prefix_reuse_parse(const char *split, bool axes_off, bool given)
{
	char program[] = "anemone", serve[] = "serve", off[] = TEST_AXES_OFF,
	     draft[] = "--speculative=2", rows[] = "--rows=8",
	     tokens[] = TEST_GIVEN_REUSE_WORD, tables[] = "tables",
	     weights[] = "weights", placement[TEST_PLACEMENT_BYTES];
	(void)snprintf(placement, sizeof(placement), "--placement=%s", split);
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
	int count = TEST_OPTION_START;
	if (axes_off)
		arguments[count++] = off;
	arguments[count++] = placement;
	if (axes_off) {
		arguments[count++] = draft;
		arguments[count++] = rows;
	}
	if (given)
		arguments[count++] = tokens;
	arguments[count++] = tables;
	arguments[count++] = weights;
	const uint32_t expected =
		given ? TEST_GIVEN_REUSE_TOKENS :
		!axes_off && strncmp(split, "pp5", strlen("pp5")) == 0 ?
			0u :
			STEP_WIDE_LEAST_ROWS;
	struct axis_arguments_record expanded = { 0 };
	return axis_expand(count, arguments, &expanded) &&
	       parse_arguments(expanded.count, expanded.values) &&
	       prefix_reuse_tokens == expected;
}

static bool prefix_reuse_cases(void)
{
	bool passed = true;
	for (size_t split = 0; split < TEST_SPLITS; split++)
		for (unsigned form = 0; form < TEST_REUSE_FORMS; form++) {
			axis_cases_run++;
			const pid_t child = fork();
			if (child == 0)
				_exit(prefix_reuse_parse(
					      split_names[split],
					      (form & TEST_REUSE_AXES_OFF) != 0,
					      (form & TEST_REUSE_GIVEN) != 0) ?
					      0 :
					      1);
			int status = 0;
			const bool case_passed =
				child > 0 &&
				waitpid(child, &status, 0) == child &&
				WIFEXITED(status) && WEXITSTATUS(status) == 0;
			if (!case_passed)
				(void)fprintf(
					stderr,
					"failed prefix reuse tokens: %s serve%s%s\n",
					split_names[split],
					(form & TEST_REUSE_AXES_OFF) != 0 ?
						" " TEST_AXES_OFF :
						"",
					(form & TEST_REUSE_GIVEN) != 0 ?
						" " TEST_GIVEN_REUSE_WORD :
						"");
			passed = case_passed && passed;
		}
	return passed;
}

/* The knobs that one focus of PP5 gives a serve: --prefill_lead_chunks (ttft) and --decode_lane_hold (decode). Every
 * other focus and split keeps the raw value, a given one wins, and a split that does not take the knob refuses it. */
struct focus_knob {
	const char *focus, *given_word;
	const uint32_t *value;
	uint32_t raw, by_focus, given;
	bool is_every_split; /* else the pipeline splits' */
};
#define TEST_FOCUS_KNOBS 2u
static const struct focus_knob focus_knobs[TEST_FOCUS_KNOBS] = {
	{ "--focus=ttft", "--prefill_lead_chunks=2", &prefill_lead_chunks, 1u,
	  3u, 2u, true },
	{ "--focus=decode", "--decode_lane_hold=50", &ds41f_decode_lane_hold, 0,
	  100u, 50u, false },
};
#define TEST_FOCUSES 5u
#define TEST_FOCUS_WORDS 3u /* the split, the focus and one more */
static const char *const test_focuses[TEST_FOCUSES] = {
	NULL, "--focus=balanced", "--focus=ttft", "--focus=decode",
	"--focus=prefill"
};

/* A serve of split with focus (or a map's folder) and word (NULL: none), in a child: whether it is taken and *value is
 * expected, or, with is_refused, whether it is refused */
static bool focus_knob_case(const char *split, const char *focus,
			    const char *word, const uint32_t *value,
			    uint32_t expected, bool is_refused)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0) {
		char program[] = "anemone", serve[] = "serve",
		     tables[] = "tables", weights[] = "weights",
		     words[TEST_FOCUS_WORDS][TEST_PLACEMENT_BYTES];
		(void)snprintf(words[0], sizeof(words[0]), "--placement=%s",
			       split);
		char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve,
							    words[0] };
		int count = TEST_OPTION_START + 1;
		const char *const more[] = { focus, word };
		for (size_t index = 0; index < sizeof(more) / sizeof(more[0]);
		     index++)
			if (more[index] != NULL) {
				(void)snprintf(words[index + 1],
					       sizeof(words[0]), "%s",
					       more[index]);
				arguments[count++] = words[index + 1];
			}
		arguments[count++] = tables;
		arguments[count++] = weights;
		struct axis_arguments_record expanded = { 0 };
		parse_given_words(count, arguments);
		const bool is_taken =
			axis_expand(count, arguments, &expanded) &&
			parse_arguments(expanded.count, expanded.values);
		_exit((is_refused ? !is_taken :
				    is_taken && *value == expected) ?
			      0 :
			      1);
	}
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(stderr, "failed focus knob: %s serve %s %s\n",
			      split, focus == NULL ? "" : focus,
			      word == NULL ? "" : word);
	return passed;
}

/* A serve's draft as its start resolves it. */
enum test_draft_knob {
	TEST_ROWS,
	TEST_BLOCK,
	TEST_POSITIONS,
	TEST_SAMPLED_BLOCK,
	TEST_POLICY,
	TEST_BASE_US,
	TEST_TAIL_US,
	TEST_ROW_US,
	TEST_ROUND_STEPS,
	TEST_ACCEPTANCE,
	TEST_PROBE_ROUNDS,
	TEST_DRAFT_KNOBS
};
#define TEST_DRAFT_WORDS 4u

/* Whether a serve with words resolves its draft to wanted. */
static bool serve_draft_case(const char *const words[TEST_DRAFT_WORDS],
			     const uint32_t wanted[TEST_DRAFT_KNOBS])
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0) {
		static char given[TEST_DRAFT_WORDS][TEST_PLACEMENT_BYTES];
		char program[] = "anemone", serve[] = "serve",
		     tables[] = "tables", weights[] = "weights",
		     *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
		int count = TEST_OPTION_START;
		for (size_t at = 0; at < TEST_DRAFT_WORDS && words[at] != NULL;
		     at++) {
			(void)snprintf(given[at], sizeof(given[at]), "%s",
				       words[at]);
			arguments[count++] = given[at];
		}
		arguments[count++] = tables;
		arguments[count++] = weights;
		struct axis_arguments_record expanded = { 0 };
		if (!axis_expand(count, arguments, &expanded) ||
		    !parse_arguments(expanded.count, expanded.values))
			_exit(1);
		const uint32_t found[TEST_DRAFT_KNOBS] = {
			[TEST_ROWS] = step_rows[0],
			[TEST_BLOCK] = draft_block,
			[TEST_POSITIONS] = draft_positions,
			[TEST_SAMPLED_BLOCK] = draft_sampled_block,
			[TEST_POLICY] = draft_policy.depth_policy,
			[TEST_BASE_US] = draft_policy.base_us,
			[TEST_TAIL_US] = draft_policy.tail_us,
			[TEST_ROW_US] = draft_policy.row_us,
			[TEST_ROUND_STEPS] = draft_round_steps,
			[TEST_ACCEPTANCE] = draft_session_acceptance,
			[TEST_PROBE_ROUNDS] = draft_policy.probe_rounds
		};
		int wrong = 0;
		for (size_t knob = 0; knob < TEST_DRAFT_KNOBS; knob++)
			if (found[knob] != wanted[knob]) {
				(void)fprintf(stderr,
					      "draft knob %zu: %u, not %u\n",
					      knob, found[knob], wanted[knob]);
				wrong = 1;
			}
		_exit(wrong);
	}
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	for (size_t at = 0;
	     !passed && at < TEST_DRAFT_WORDS && words[at] != NULL; at++)
		(void)fprintf(stderr, "failed serve draft: %s\n", words[at]);
	return passed;
}

/* PP5_FITQ2 --concurrency=single drafts as plain PP5 does, whatever the focus; its other starts keep the draft of
 * PP5_A4NX's rows, and so does PP5_A4NX with it. Those of the cost objective on the FITQ 2.0 pipelines probe sooner. A
 * given word stands. */
#define TEST_FITQ2_START "--placement=pp5_fitq2", FITQ2_FOLDER
#define TEST_FITQ2_FOUR "--placement=pp4_fitq2", FITQ2_FOLDER
#define TEST_FITQ2_PROBE_ROUNDS 3u
#define TEST_ONE_USER "--concurrency=single"
static bool lone_draft_cases(void)
{
	static const uint32_t own[TEST_DRAFT_KNOBS] = {
		8,
		5,
		5,
		0,
		DRAFT_DEPTH_COST,
		DRAFT_DEFAULT_BASE_US,
		DRAFT_DEFAULT_TAIL_US,
		DRAFT_DEFAULT_ROW_US,
		1,
		6,
		TEST_FITQ2_PROBE_ROUNDS
	};
	static const uint32_t own_probe[TEST_DRAFT_KNOBS] = {
		8,
		5,
		5,
		0,
		DRAFT_DEPTH_COST,
		DRAFT_DEFAULT_BASE_US,
		DRAFT_DEFAULT_TAIL_US,
		DRAFT_DEFAULT_ROW_US,
		1,
		6,
		DRAFT_DEFAULT_PROBE_ROUNDS
	};
	static const uint32_t own_lone[TEST_DRAFT_KNOBS] = {
		6,
		5,
		5,
		0,
		DRAFT_DEPTH_COST,
		DRAFT_DEFAULT_BASE_US,
		DRAFT_DEFAULT_TAIL_US,
		DRAFT_DEFAULT_ROW_US,
		1,
		6,
		DRAFT_DEFAULT_PROBE_ROUNDS
	};
	static const uint32_t pp5[TEST_DRAFT_KNOBS] = {
		8,
		7,
		7,
		5,
		DRAFT_DEPTH_RATE,
		TEST_PP5_DRAFT_BASE_US,
		TEST_PP5_DRAFT_TAIL_US,
		TEST_PP5_DRAFT_ROW_US,
		2,
		0,
		DRAFT_DEFAULT_PROBE_ROUNDS
	};
	static const uint32_t given_policy[TEST_DRAFT_KNOBS] = {
		8,
		7,
		7,
		5,
		DRAFT_DEPTH_COST,
		TEST_PP5_DRAFT_BASE_US,
		TEST_PP5_DRAFT_TAIL_US,
		TEST_PP5_DRAFT_ROW_US,
		2,
		0,
		DRAFT_DEFAULT_PROBE_ROUNDS
	};
	static const struct {
		const char *words[TEST_DRAFT_WORDS];
		const uint32_t *wanted;
	} cases[] = {
		{ { "--placement=pp5" }, pp5 },
		{ { TEST_FITQ2_START }, own },
		{ { TEST_FITQ2_START, "--concurrency=balanced" }, own },
		{ { TEST_FITQ2_START, "--concurrency=multiple",
		    "--focus=decode" },
		  own },
		{ { TEST_FITQ2_START, "--draft_probe_rounds=8" }, own_probe },
		{ { TEST_FITQ2_FOUR }, own },
		{ { TEST_FITQ2_FOUR, TEST_ONE_USER }, pp5 },
		{ { TEST_FITQ2_START, TEST_ONE_USER }, pp5 },
		{ { TEST_FITQ2_START, TEST_ONE_USER, "--focus=decode" }, pp5 },
		{ { TEST_FITQ2_START, TEST_ONE_USER, "--focus=ttft" }, pp5 },
		{ { TEST_FITQ2_START, TEST_ONE_USER, "--category=code" }, pp5 },
		{ { TEST_FITQ2_START, TEST_ONE_USER, "--session_slots=1" },
		  pp5 },
		{ { TEST_FITQ2_START, TEST_ONE_USER, "--draft_policy=1" },
		  given_policy },
		{ { "--placement=pp5_a4nx", TEST_ONE_USER }, own_lone },
	};
	bool passed = true;
	for (size_t at = 0; at < sizeof(cases) / sizeof(cases[0]); at++)
		passed = serve_draft_case(cases[at].words, cases[at].wanted) &&
			 passed;
	return passed;
}

/* A start without a decode lane names a given hold, which is then without effect, and is silent without one. */
#define TEST_IDLE_LINE "decode lane hold: 100 without effect: no lane starts\n"
static bool lane_idle_case(void)
{
	static const uint32_t holds[] = { 0, 100u };
	static const char *const lines[] = { "", TEST_IDLE_LINE };
	const uint32_t kept = ds41f_decode_lane_hold;
	bool passed = true;
	for (size_t at = 0; at < sizeof(holds) / sizeof(holds[0]); at++) {
		char text[TEST_PLACEMENT_BYTES] = "";
		FILE *const out = fmemopen(text, sizeof(text), "w");
		if (out == NULL)
			return false;
		ds41f_decode_lane_hold = holds[at];
		model_options()->lane_idle(out);
		passed = fclose(out) == 0 && strcmp(text, lines[at]) == 0 &&
			 passed;
	}
	ds41f_decode_lane_hold = kept;
	return passed;
}

/* A prompt chunk's index scan and dense products. Test each split's defaults and explicit choices separately.
 * The scan is free on every split. The products take a nonzero mask only on the four splits with full CMP chunks. */
static bool chunk_kernel_cases(void)
{
	static const struct {
		const char *split, *folder;
		uint32_t scan, products;
		bool takes_products;
	} splits[] = {
		{ "pp5", NULL, 1, 0, true },
		{ "pp5_a4nx", NULL, 0, 0, false },
		{ "pp5_fitq2", FITQ2_FOLDER, 1, 0, true },
		{ "pp4_fitq2", FITQ2_FOLDER, 1, 0, true },
		{ "tp4_pro", NULL, 0, 0, false },
		{ "tp4_exl3", NULL, 0, 0, false },
		{ "tp4_a4nx", NULL, 0, 0, false },
		{ "tp4_fitq", NULL, 0, 0, false },
		{ "tp4_fitq2", FITQ2_FOLDER, 1, DS41F_PROMPT_TP4, true },
	};
	bool passed = true;
	for (size_t at = 0; at < sizeof(splits) / sizeof(splits[0]); at++) {
		static const char *const words[] = { NULL,
						     "--index_span_kernels=0",
						     "--index_span_kernels=1" };
		const uint32_t wanted[] = { splits[at].scan, 0, 1 };
		for (size_t word = 0; word < sizeof(words) / sizeof(words[0]);
		     word++)
			passed = focus_knob_case(splits[at].split,
						 splits[at].folder, words[word],
						 &ds41f_index_span_kernels,
						 wanted[word], false) &&
				 passed;
		const char *const split = splits[at].split,
				  *const folder = splits[at].folder;
		const uint32_t *const fast = &ds41f_prefill_fast_math;
		passed =
			focus_knob_case(split, folder, NULL, fast, 0, false) &&
			focus_knob_case(split, folder, "--prefill_fast_math=0",
					fast, 0, false) &&
			focus_knob_case(split, folder, "--prefill_fast_math=1",
					fast, 1, !splits[at].takes_products) &&
			focus_knob_case(split, folder, "--prefill_fast_math=2",
					fast, 0, true) &&
			focus_knob_case(split, folder, "--prefill_fast_math=4",
					fast, 0, true) &&
			focus_knob_case(split, folder, "--prefill_fast_math=8",
					fast, 0, true) &&
			focus_knob_case(split, folder, "--prefill_fast_math=12",
					fast, 0, true) &&
			focus_knob_case(split, folder, "--prefill_fast_math=15",
					fast, 0, true) &&
			focus_knob_case(split, folder, "--prefill_fast_math=16",
					fast, DS41F_FAST_ATTENTION,
					!splits[at].takes_products) &&
			focus_knob_case(split, folder, "--prefill_fast_math=32",
					fast, 0, true) &&
			passed;
		const uint32_t *const mask = &ds41f_prompt_products;
		passed = focus_knob_case(split, folder, NULL, mask,
					 splits[at].products, false) &&
			 focus_knob_case(split, folder, "--prompt_products=0",
					 mask, 0, false) &&
			 focus_knob_case(split, folder, "--prompt_products=31",
					 mask, DS41F_PROMPT_ALL,
					 !splits[at].takes_products) &&
			 focus_knob_case(split, folder, "--prompt_products=32",
					 mask, 0, true) &&
			 passed;
	}
	return passed;
}

#define TEST_SPREAD_WORD "--spread_prompt_layers=1"
static bool focus_knob_cases(void)
{
	bool passed = lane_idle_case();
	for (size_t at = 0;
	     at < (size_t)TEST_FOCUS_KNOBS * TEST_SPLITS * TEST_FOCUSES; at++) {
		const struct focus_knob *const knob =
			&focus_knobs[at / TEST_FOCUSES / TEST_SPLITS];
		const char *const split =
			split_names[at / TEST_FOCUSES % TEST_SPLITS];
		const char *const focus = test_focuses[at % TEST_FOCUSES];
		const bool is_given_by_focus =
			focus != NULL && strcmp(focus, knob->focus) == 0 &&
			strcmp(split, "pp5") == 0;
		const bool is_taken = knob->is_every_split ||
				      strncmp(split, "pp5", strlen("pp5")) == 0;
		passed = focus_knob_case(split, focus, NULL, knob->value,
					 is_given_by_focus ? knob->by_focus :
							     knob->raw,
					 false) &&
			 passed;
		passed = focus_knob_case(split, focus, knob->given_word,
					 knob->value, knob->given, !is_taken) &&
			 passed;
	}
	/* a start without a lane keeps focus=decode, whose hold then has no effect */
	passed = focus_knob_case("pp5", "--focus=decode", "--decode_lane=0",
				 &ds41f_decode_lane, 0, false) &&
		 passed;
	/* PP5_FITQ2 shares PP5_A4NX's axis rows, which have no lane: its serve has one of its own unless given, whose
	 * steps take up to four users where it holds enough of them, and a focus on prompts changes it */
	enum {
		PROMPT_LANE = 2, /* with a focus on prompts */
		PP5_LANE = 5,
		LANE = DS41F_PP5_FITQ2_DECODE_LANE,
		USERS = DS41F_PP5_FITQ2_LANE_USERS,
		STEPS = DS41F_PP5_FITQ2_LANE_STEPS,
		MOST = DS41F_PP5_FITQ2_STEP_USERS,
		PAIRS = DS41F_PP5_FITQ2_PAIR_USERS
	};
	static const struct {
		const char *split, *folder, *word;
		uint32_t lane, users, steps, most;
	} lanes[] = {
		{ "pp5", NULL, NULL, PP5_LANE, 0, 0, DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--session_slots=7", PP5_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--concurrency=single", PP5_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--concurrency=multiple", PP5_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--focus=decode", PP5_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--focus=prefill", PROMPT_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--focus=ttft", PROMPT_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5", NULL, "--decode_lane=2", PROMPT_LANE, 0, 0,
		  DS41F_DRAFT_PAIR },
		{ "pp5_fitq2", FITQ2_FOLDER, NULL, LANE, USERS, STEPS, MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--decode_lane=0", 0, 0, 0, MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--decode_lane=1", 1, USERS, STEPS,
		  MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--speculative=0", LANE, 0, 0,
		  MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--session_slots=5", LANE, USERS,
		  STEPS, MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--session_slots=4", LANE, 0, 0,
		  MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--pair_max_users=2", LANE, USERS,
		  STEPS, DS41F_DRAFT_PAIR },
		{ "pp5_fitq2", FITQ2_FOLDER, "--focus=decode", LANE, USERS,
		  STEPS, MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--focus=prefill", PROMPT_LANE,
		  USERS, STEPS, MOST },
		{ "pp5_fitq2", FITQ2_FOLDER, "--focus=ttft", PROMPT_LANE, USERS,
		  STEPS, MOST },
		{ "pp5_a4nx", NULL, "--session_slots=7", 0, 0, 0,
		  DS41F_DRAFT_PAIR },
	};
	const uint32_t *const lane_knobs[] = { &ds41f_decode_lane,
					       &ds41f_lane_pair_users_from,
					       &ds41f_lane_pair_steps,
					       &ds41f_pair_max_users };
	for (size_t at = 0; at < sizeof(lanes) / sizeof(lanes[0]); at++) {
		const uint32_t wanted[] = { lanes[at].lane, lanes[at].users,
					    lanes[at].steps, lanes[at].most };
		for (size_t knob = 0;
		     knob < sizeof(lane_knobs) / sizeof(lane_knobs[0]); knob++)
			passed = focus_knob_case(lanes[at].split,
						 lanes[at].folder,
						 lanes[at].word,
						 lane_knobs[knob], wanted[knob],
						 false) &&
				 passed;
	}
	/* and steps of several users without a prompt where its sessions are as many as they need */
	static const struct {
		const char *split, *folder, *word;
		uint32_t users;
	} pairs[] = {
		{ "pp5_fitq2", FITQ2_FOLDER, "--session_slots=max", PAIRS },
		{ "pp5_fitq2", FITQ2_FOLDER, "--session_slots=7", PAIRS },
		{ "pp5_fitq2", FITQ2_FOLDER, "--session_slots=6", 0 },
		{ "pp5_fitq2", FITQ2_FOLDER, "--decode_lane=0", PAIRS },
		{ "pp5_fitq2", FITQ2_FOLDER, "--speculative=0", 0 },
		{ "pp5_fitq2", FITQ2_FOLDER, "--pair_users_from=0", 0 },
		{ "pp5_fitq2", FITQ2_FOLDER, "--pair_users_from=1", 1 },
		{ "pp5", NULL, "--session_slots=7", 0 },
		{ "pp5_a4nx", NULL, "--session_slots=7", 0 },
	};
	for (size_t at = 0; at < sizeof(pairs) / sizeof(pairs[0]); at++)
		passed = focus_knob_case(pairs[at].split, pairs[at].folder,
					 pairs[at].word, &ds41f_pair_users_from,
					 pairs[at].users, false) &&
			 passed;
	passed = focus_knob_case("pp5_fitq2", FITQ2_FOLDER, NULL,
				 &draft_lone_rounds, 0, false) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--draft_lone_rounds=1", &draft_lone_rounds,
				 DRAFT_LONE_ROUNDS, false) &&
		 focus_knob_case("tp4_pro", NULL, "--draft_lone_rounds=1",
				 &draft_lone_rounds, 0, true) &&
		 passed;
	passed = focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--lane_more_steps_from=1",
				 &ds41f_lane_more_steps_from, 1u, false) &&
		 focus_knob_case("tp4_pro", NULL, "--lane_more_steps_from=1",
				 &ds41f_lane_more_steps_from, 0, true) &&
		 passed;
	passed = focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--pair_target_rows=16",
				 &ds41f_pair_target_rows, SHARED_SLABS_ROWS,
				 false) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--pair_target_rows=12",
				 &ds41f_pair_target_rows, 0, true) &&
		 focus_knob_case("pp5", NULL, "--pair_target_rows=16",
				 &ds41f_pair_target_rows, 0, true) &&
		 focus_knob_case("tp4_pro", NULL, "--pair_target_rows=16",
				 &ds41f_pair_target_rows, 0, true) &&
		 passed;
	passed = focus_knob_case("tp4_pro", NULL, "--core_row_blocks=4",
				 &ds41f_core_row_blocks, 0, true) &&
		 passed;
	passed = focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--tp_chunk_kernels=3",
				 &ds41f_tp_chunk_kernels,
				 DS41F_TP_CHUNK_RANK | DS41F_TP_CHUNK_SLICES,
				 false) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--tp_chunk_kernels=1",
				 &ds41f_tp_chunk_kernels, 0, true) &&
		 focus_knob_case("tp4_pro", NULL, "--tp_chunk_kernels=1",
				 &ds41f_tp_chunk_kernels, 0, true) &&
		 passed;
	/* all of them by default there, with a set for several users too, and on no other split of a folder */
	passed = focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_tp_chunk_kernels, DS41F_TP_CHUNK_ALL,
				 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--concurrency=multiple",
				 &ds41f_tp_chunk_kernels, DS41F_TP_CHUNK_ALL,
				 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_prefill_row_owners, 0, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_owners=1",
				 &ds41f_prefill_row_owners, 1, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_owners=1", &engram_io_threads,
				 ENGRAM_FRONT_IO_THREADS, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--engram_io_method=2", &engram_io_method,
				 STORAGE_FLIGHT_AIO + 1u, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--engram_io_method=3", &engram_io_method, 0,
				 true) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &engram_io_threads,
				 ENGRAM_STEP_IO_THREADS_DEFAULT, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_owners=2",
				 &ds41f_prefill_row_owners, 0, true) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--prefill_row_owners=1",
				 &ds41f_prefill_row_owners, 0, true) &&
		 focus_knob_case("tp4_pro", NULL, "--prefill_row_owners=1",
				 &ds41f_prefill_row_owners, 0, true) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_prefill_row_heads, 1, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_heads=0",
				 &ds41f_prefill_row_heads, 0, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_heads=2",
				 &ds41f_prefill_row_heads, 0, true) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_prefill_row_waits,
				 DS41F_ROW_WAITS_STRIPED, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_waits=0",
				 &ds41f_prefill_row_waits, 0, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--prefill_row_waits=3",
				 &ds41f_prefill_row_waits, 0, true) &&
		 focus_knob_case(
			 "tp4_fitq2", FITQ2_FOLDER, "--tp_chunk_kernels=15",
			 &ds41f_tp_chunk_kernels,
			 DS41F_TP_CHUNK_ALL & ~DS41F_TP_CHUNK_VECTOR_DOWN,
			 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--tp_chunk_kernels=31",
				 &ds41f_tp_chunk_kernels, DS41F_TP_CHUNK_ALL,
				 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--tp_chunk_kernels=0",
				 &ds41f_tp_chunk_kernels, 0, false) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_tp_chunk_kernels, 0, false) &&
		 focus_knob_case("tp4_fitq", NULL, NULL,
				 &ds41f_tp_chunk_kernels, 0, false) &&
		 passed;
	/* the experts' short runs and the split n-gram projection are its defaults as well, on no other split */
	passed = focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_fitq2_fast, DS41F_FITQ2_FAST_ALL,
				 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER, "--fitq2_fast=111",
				 &ds41f_fitq2_fast, DS41F_FITQ2_FAST_DEFAULT,
				 false) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_fitq2_fast, DS41F_FITQ2_FAST_DEFAULT,
				 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER, NULL,
				 &ds41f_tp_engram_split, 1, false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--tp_engram_split=0", &ds41f_tp_engram_split,
				 0, false) &&
		 focus_knob_case("tp4_fitq", NULL, NULL, &ds41f_tp_engram_split,
				 0, false) &&
		 passed;
	static const struct {
		const char *split, *folder, *word;
		uint32_t shells;
		bool refused;
	} shells[] = {
		{ "pp5", NULL, NULL, DS41F_STEP_SHELL_PIPELINE, false },
		{ "pp5", NULL, "--step_shell_kernels=0", 0, false },
		{ "pp5_fitq2", FITQ2_FOLDER, NULL, DS41F_STEP_SHELL_PIPELINE,
		  false },
		{ "pp5_fitq2", FITQ2_FOLDER, "--step_shell_kernels=0", 0,
		  false },
		{ "pp4_fitq2", FITQ2_FOLDER, NULL, DS41F_STEP_SHELL_PIPELINE,
		  false },
		{ "pp5_a4nx", NULL, NULL, 0, false },
		{ "tp4_fitq2", FITQ2_FOLDER, NULL, 0, false },
		{ "pp5_a4nx", NULL, "--step_shell_kernels=32",
		  DS41F_STEP_SHELL_PIPELINE, false },
		{ "tp4_fitq2", FITQ2_FOLDER, "--concurrency=multiple",
		  DS41F_STEP_SHELL_EIGHT, false },
		{ "tp4_fitq2", FITQ2_FOLDER, "--step_shell_kernels=32",
		  DS41F_STEP_SHELL_PIPELINE, false },
	};
	for (size_t at = 0; at < sizeof(shells) / sizeof(shells[0]); at++)
		passed = focus_knob_case(shells[at].split, shells[at].folder,
					 shells[at].word,
					 &ds41f_step_shell_kernels,
					 shells[at].shells,
					 shells[at].refused) &&
			 passed;
	passed = focus_knob_case("pp5_fitq2", FITQ2_FOLDER,
				 "--prefill_focus_share=1",
				 &prefill_focus_share, 0, true) &&
		 focus_knob_case("tp4_fitq", NULL, "--prefill_focus_share=1",
				 &prefill_focus_share, 0, true) &&
		 passed;
	passed = focus_knob_case("pp5", NULL, NULL, &queue_pass_loads, 0,
				 false) &&
		 focus_knob_case("tp4_fitq2", FITQ2_FOLDER,
				 "--queue_pass_loads=1", &queue_pass_loads,
				 SERVER_PASS_LOADS, false) &&
		 focus_knob_case("pp5", "--cache_scope=1",
				 "--queue_pass_loads=1", &queue_pass_loads, 0,
				 true) &&
		 passed;
	passed = lone_draft_cases() && passed;
	/* the cuts of --spread_prompt_layers are PP5_FITQ2's: no focus gives them, every other split refuses them,
	 * PP4_FITQ2 too */
	for (size_t at = 0; at < TEST_SPLITS; at++)
		passed =
			focus_knob_case(split_names[at], NULL, TEST_SPREAD_WORD,
					&ds41f_spread_prompt_layers, 1, true) &&
			passed;
	passed = focus_knob_case("pp5_fitq2", FITQ2_FOLDER, TEST_SPREAD_WORD,
				 &ds41f_spread_prompt_layers, 1, false) &&
		 focus_knob_case("pp5_fitq2", FITQ2_FOLDER, "--focus=prefill",
				 &ds41f_spread_prompt_layers, 0, false) &&
		 focus_knob_case("pp4_fitq2", FITQ2_FOLDER, TEST_SPREAD_WORD,
				 &ds41f_spread_prompt_layers, 1, true) &&
		 passed;
	/* a chunk's attention core in its joined form by default there alone */
	static const struct {
		const char *split, *folder, *word;
		uint32_t blocks;
	} cores[] = {
		{ "pp5", NULL, NULL, DS41F_CORE_ROW_BLOCKS_BY_LOAD },
		{ "pp5_fitq2", FITQ2_FOLDER, NULL,
		  DS41F_CORE_ROW_BLOCKS_JOINED },
		{ "pp5_fitq2", FITQ2_FOLDER, "--core_row_blocks=0", 0 },
		{ "pp5_fitq2", FITQ2_FOLDER, "--core_row_blocks=4",
		  DS41F_CORE_ROW_BLOCKS_BESIDE },
		{ "pp5_a4nx", NULL, NULL, DS41F_CORE_ROW_BLOCKS_BY_LOAD },
	};
	for (size_t at = 0; at < sizeof(cores) / sizeof(cores[0]); at++)
		passed = focus_knob_case(cores[at].split, cores[at].folder,
					 cores[at].word, &ds41f_core_row_blocks,
					 cores[at].blocks, false) &&
			 passed;
	return chunk_kernel_cases() && passed;
}

/* Whether the command's line with the split and up to TEST_KNOB_WORDS words behind it is taken. */
#define TEST_KNOB_WORDS 6u
static bool words_parse(const char *command, const char *split,
			const char *const words[TEST_KNOB_WORDS])
{
	char program[] = "anemone", messages[] = "messages",
	     tables[] = "tables", weights[] = "weights",
	     name[TEST_PLACEMENT_BYTES], placement[TEST_PLACEMENT_BYTES],
	     given[TEST_KNOB_WORDS][TEST_PLACEMENT_BYTES];
	(void)snprintf(name, sizeof(name), "%s", command);
	(void)snprintf(placement, sizeof(placement), "--placement=%s", split);
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, name, placement };
	int count = TEST_OPTION_START + 1;
	for (size_t word = 0; word < TEST_KNOB_WORDS && words[word] != NULL;
	     word++) {
		(void)snprintf(given[word], sizeof(given[word]), "%s",
			       words[word]);
		arguments[count++] = given[word];
	}
	if (strcmp(command, "generate") == 0)
		arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	return axis_expand(count, arguments, &expanded) &&
	       parse_arguments(expanded.count, expanded.values);
}

/* Whether a serve of split over a FITQ 2.0 folder with row's four values is taken */
static bool borrowed_row_taken(const char *split, const struct axis_choice *row)
{
	char program[] = "anemone", serve[] = "serve", folder[] = FITQ2_FOLDER,
	     tables[] = "tables", weights[] = "weights",
	     placement[TEST_PLACEMENT_BYTES],
	     words[TEST_AXES][TEST_PLACEMENT_BYTES];
	(void)snprintf(placement, sizeof(placement), "--placement=%s", split);
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve, placement,
						    folder };
	int count = TEST_OPTION_START + 1 + 1; /* the split, the folder */
	for (size_t axis = 0; axis < TEST_AXES; axis++) {
		(void)snprintf(words[axis], sizeof(words[axis]), "--%s=%s",
			       axis_names[axis], row->value[axis]);
		arguments[count++] = words[axis];
	}
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	return axis_expand(count, arguments, &expanded) &&
	       parse_arguments(expanded.count, expanded.values);
}

/* anemone serve --help-scheduling keeps its three words, so that the run finds it; the same words with an axis or a
 * path are a serve, whose base is inserted. */
static bool scheduling_help_cases(void)
{
	char program[] = "anemone", serve[] = "serve",
	     help[] = "--help-scheduling", tables[] = "tables";
	char *arguments[] = { program, serve, help, tables };
	const int with_a_path = (int)(sizeof(arguments) / sizeof(arguments[0]));
	struct axis_arguments_record alone = { 0 }, started = { 0 };
	const bool passed =
		axis_expand(with_a_path - 1, arguments, &alone) &&
		scheduling_help_asked(alone.count, alone.values) &&
		axis_expand(with_a_path, arguments, &started) &&
		started.count > with_a_path &&
		!scheduling_help_asked(started.count, started.values);
	axis_arguments_free(&alone);
	axis_arguments_free(&started);
	char *text = NULL;
	size_t bytes = 0;
	FILE *const stream = open_memstream(&text, &bytes);
	if (stream == NULL)
		return false;
	scheduling_usage(stream);
	const bool current =
		fclose(stream) == 0 && text != NULL &&
		strstr(text, "--prefill_chunk_rows=0|256..4096") != NULL &&
		strstr(text, "--prefill_decode_rows=0|256..4096") != NULL &&
		strstr(text, "1024 or 2048 wide rows") != NULL &&
		strstr(text, "30 on tp4_fitq2, 22 there") != NULL &&
		strstr(text, "axes select order 3") != NULL &&
		strstr(text, "# serve axes 1024/1, waiters0, order3") != NULL &&
		strstr(text, "give order 2") != NULL;
	free(text);
	return passed && current;
}

/* Every tuple of the rows a split takes from another (gpu_splits.h axes_of) starts on it, but for those the rows hold
 * and exactness=exact, which neither FITQ 2.0 split has. A knob the borrowed rows give and the split refuses fails
 * here. */
static bool borrowed_row_cases(void)
{
	size_t rows = 0;
	const struct axis_choice *const all = axis_choices_entry(&rows);
	bool passed = true;
	for (size_t at = 0; at < GPU_SPLITS * rows; at++) {
		const struct gpu_split *const split = &gpu_splits[at / rows];
		const struct axis_choice *const row = &all[at % rows];
		if (split->axes_of == NULL ||
		    strcmp(split->axes_of, row->gpu_split) != 0)
			continue;
		const bool expected =
			row->hold[0] == '\0' &&
			strcmp(row->value[TEST_EXACTNESS], "exact") != 0;
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(borrowed_row_taken(split->name, row) == expected ?
				      0 :
				      1);
		int status = 0;
		const bool good = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!good)
			(void)fprintf(stderr,
				      "failed borrowed row: %s %s/%s/%s/%s\n",
				      split->name, row->value[TEST_CATEGORY],
				      row->value[TEST_EXACTNESS],
				      row->value[TEST_CONCURRENCY],
				      row->value[TEST_FOCUS]);
		passed = good && passed;
	}
	return passed;
}

/* What a parse leaves for a serve: the model's numbers, then the engine's that a split or an axis row may change */
#define TWIN_ENGINE_NUMBERS 26u
struct twin_values {
	uint32_t numbers[DS41F_NUMBER_OPTIONS], engine[TWIN_ENGINE_NUMBERS];
	uint32_t cards; /* --card_order's; 0: none, the split finds its own */
	bool has_layout, taken;
};
static struct twin_values twin_parsed(const char *split,
				      const char *const words[TEST_KNOB_WORDS])
{
	struct twin_values values = { 0 };
	int ends[TEST_PIPE_ENDS]; /* read, written */
	if (pipe(ends) != 0)
		return values;
	const pid_t child = fork();
	if (child == 0) {
		values.taken = words_parse("serve", split, words);
		values.cards = card_count;
		values.has_layout = layout_text != NULL;
		for (size_t row = 0; row < DS41F_NUMBER_OPTIONS; row++)
			values.numbers[row] =
				*ds41f_number_options[row].numbers;
		const uint32_t engine_numbers[] = {
			step_rows[0],
			wide_rows,
			context_tokens,
			session_slots,
			session_slots_max ? 1u : 0u,
			pipeline_steps,
			pipeline_order,
			pipeline_arrival,
			pipeline_retire,
			side_copies,
			prefill_order,
			prefill_prompt_chunks,
			prefill_shared_chunks_applied(),
			prefill_mixed_chunks_applied(),
			speculative,
			draft_policy.depth_policy,
			draft_policy.base_us,
			draft_policy.probe_rounds,
			draft_block,
			draft_positions,
			draft_sampled_block,
			draft_round_steps,
			draft_lone_rounds,
			draft_session_acceptance,
			(uint32_t)numerics,
			(uint32_t)cmp_order
		};
		_Static_assert(sizeof(engine_numbers) == sizeof(values.engine),
			       "each number has its place");
		(void)memcpy(values.engine, engine_numbers,
			     sizeof(engine_numbers));
		_exit(write(ends[1], &values, sizeof(values)) ==
				      (ssize_t)sizeof(values) ?
			      0 :
			      1);
	}
	(void)close(ends[1]);
	int status = 0;
	if (child < 0 ||
	    read(ends[0], &values, sizeof(values)) != (ssize_t)sizeof(values) ||
	    waitpid(child, &status, 0) != child || status != 0)
		values.taken = false;
	(void)close(ends[0]);
	return values;
}

/* PP4_FITQ2 is PP5_FITQ2 over four cards: a serve of either has the same numbers, with an axis word or without, but for
 * the first original layer, which only PP5_FITQ2's PRO moves, and for the rows' five cards and cuts of them, which
 * PP4_FITQ2 leaves out. */
static bool pipeline_twin_cases(void)
{
	static const char *const words[] = { "--session_slots=max",
					     "--session_slots=2",
					     "--concurrency=single",
					     "--concurrency=multiple",
					     "--focus=decode",
					     "--focus=prefill",
					     "--focus=ttft",
					     "--category=code",
					     "--exactness=fast",
					     "--pair_target_rows=16",
					     "--cmp_order=relaxed",
					     "--wide_rows=2048",
					     "--draft_policy=1",
					     "--decode_lane=0",
					     "--core_row_blocks=4",
					     "--prefill_ladder_halves=1",
					     "--lane_more_steps_from=8" };
	bool passed = true;
	for (size_t at = 0; at < sizeof(words) / sizeof(words[0]); at++) {
		const char *const given[TEST_KNOB_WORDS] = { FITQ2_FOLDER,
							     words[at] };
		axis_cases_run++;
		struct twin_values five = twin_parsed("pp5_fitq2", given);
		const struct twin_values four = twin_parsed("pp4_fitq2", given);
		bool same = five.taken && four.taken &&
			    five.cards == TEST_ORIGINAL_CARD_COUNT &&
			    five.has_layout && four.cards == 0 &&
			    !four.has_layout;
		for (size_t row = 0; row < DS41F_NUMBER_OPTIONS; row++)
			if (ds41f_number_options[row].numbers ==
			    &ds41f_fitq2_original_from) {
				same = same &&
				       five.numbers[row] ==
					       DS41F_PP5_FITQ2_ORIGINAL_FROM &&
				       four.numbers[row] == DS41F_LAYERS;
				five.numbers[row] = four.numbers[row];
			}
		same = same &&
		       memcmp(five.numbers, four.numbers,
			      sizeof(five.numbers)) == 0 &&
		       memcmp(five.engine, four.engine, sizeof(five.engine)) ==
			       0;
		if (!same)
			(void)fprintf(stderr, "failed pipeline twin: %s\n",
				      words[at]);
		passed = same && passed;
	}
	return passed;
}

/* --exl3_expert_rotation: by layer on TP4_EXL3 outside the exact profile, 0 beside a wire, a MoE or expert parts that
 * its refusal names (a command without it starts there as before) and on every other split's thin steps; a given value
 * wins. --routed_first: 1 on PP5_FITQ2 and on TP4_FITQ2's BATCH alone; --tp_ring_live_rows: 1 on the latter alone. Each
 * parse in a child. */
static bool rotation_default_cases(void)
{
	static const struct {
		const char *split, *words[TEST_KNOB_WORDS];
		uint32_t rotation, routed_first, live_rows;
	} cases[] = {
		{ "tp4_exl3", { NULL }, DS41F_EXL3_TC_ROTATION_LAYERS, 0u, 0u },
		{ "tp4_exl3",
		  { "--concurrency=multiple" },
		  DS41F_EXL3_TC_ROTATION_LAYERS,
		  0u,
		  0u },
		{ "tp4_exl3",
		  { "--focus=decode" },
		  DS41F_EXL3_TC_ROTATION_LAYERS,
		  0u,
		  0u },
		{ "tp4_exl3", { "--exl3_expert_rotation=0" }, 0u, 0u, 0u },
		{ "tp4_exl3",
		  { "--exl3_expert_rotation=1" },
		  DS41F_EXL3_TC_ROTATION_FOUR_WAY,
		  0u,
		  0u },
		{ "tp4_exl3", { "--exactness=exact" }, 0u, 0u, 0u },
		{ "tp4_exl3", { "--exl3_tc_moe=0" }, 0u, 0u, 0u },
		{ "tp4_exl3", { "--tp_wire_bf16=0" }, 0u, 0u, 0u },
		{ "tp4_exl3",
		  { "--tp_wire_bf16=0", "--exl3_expert_parts=8" },
		  0u,
		  0u,
		  0u },
		{ "tp4_a4nx", { NULL }, 0u, 0u, 0u },
		{ "tp4_fitq", { NULL }, 0u, 0u, 0u },
		{ "tp4_fitq",
		  { "--concurrency=multiple" },
		  DS41F_EXL3_TC_ROTATION_LAYERS,
		  0u,
		  0u },
		/* its own word in TP4_FITQ's set */
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple" },
		  DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY,
		  1u,
		  1u },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--routed_first=0" },
		  DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY,
		  0u,
		  1u },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--exl3_expert_rotation=3" },
		  DS41F_EXL3_TC_ROTATION_LAYERS,
		  1u,
		  1u },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--tp_ring_live_rows=0" },
		  DS41F_EXL3_TC_ROTATION_LAYERS_FOUR_WAY,
		  1u,
		  0u },
		{ "tp4_fitq2", { FITQ2_FOLDER }, 0u, 0u, 0u },
		{ "pp5_fitq2", { FITQ2_FOLDER }, 0u, 1u, 0u },
		{ "pp5_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple" },
		  0u,
		  1u,
		  0u },
		{ "pp5_fitq2",
		  { FITQ2_FOLDER, "--routed_first=0" },
		  0u,
		  0u,
		  0u },
		{ "pp5", { NULL }, 0u, 0u, 0u },
		{ "tp4_pro", { NULL }, 0u, 0u, 0u },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(words_parse("serve", cases[index].split,
					  cases[index].words) &&
					      ds41f_exl3_expert_rotation ==
						      cases[index].rotation &&
					      ds41f_routed_first ==
						      cases[index].routed_first &&
					      ds41f_tp_ring_live_rows ==
						      cases[index].live_rows ?
				      0 :
				      1);
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(
				stderr,
				"failed rotation, routed-first or live-rows default: %s %s\n",
				cases[index].split,
				cases[index].words[0] != NULL ?
					cases[index].words[0] :
					"");
		passed = case_passed && passed;
	}
	return passed;
}

/* The programs of a menu that a BATCH case expects, by their places in it, each with its cost: all eight, the six a
 * serve of four sessions keeps, the three of two sessions, two from its middle, or none (a list nobody measured). */
enum { TEST_MENU_PLACES = 9 };
static const uint32_t test_menu_whole[TEST_MENU_PLACES] = { 0, 1, 2, 3, 4,
							    5, 6, 7, 8 };
static const uint32_t test_menu_of_four[TEST_MENU_PLACES] = { 0, 1, 2, 3, 4,
							      5, 8, 8, 8 };
static const uint32_t test_menu_of_two[TEST_MENU_PLACES] = { 0, 1, 3, 8, 8,
							     8, 8, 8, 8 };
static const uint32_t test_menu_inside[TEST_MENU_PLACES] = { 1, 3, 8, 8, 8,
							     8, 8, 8, 8 };

/* The BATCH programs of the concurrency=multiple set and their step costs: TP4_FITQ2 has its own menu, with a program
 * of 8 rows for four drafting sessions. A list given by hand has the costs of the menu it is, or is the beginning of,
 * or is what a serve's fit leaves of it; a list with another program has none. Each parse in a child. */
static bool batch_menu_cases(void)
{
	static const struct {
		const char *split, *words[TEST_KNOB_WORDS];
		enum ds41f_batch_menu_index menu;
		const uint32_t *places; /* NULL: no costs */
	} cases[] = {
		{ "tp4_exl3",
		  { "--concurrency=multiple" },
		  DS41F_MENU_MAPS,
		  test_menu_whole },
		{ "tp4_fitq",
		  { "--concurrency=multiple" },
		  DS41F_MENU_MAPS,
		  test_menu_whole },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple" },
		  DS41F_MENU_FITQ2,
		  test_menu_whole },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--batch_rows=8,8,12,12,16,24,32,48",
		    "--batch_verifiers=1,2,2,4,4,4,8,8" },
		  DS41F_MENU_MAPS,
		  test_menu_whole },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--batch_rows=8,8,8,12,16,24",
		    "--batch_verifiers=1,2,4,4,4,4" },
		  DS41F_MENU_FITQ2,
		  test_menu_of_four },
		{ "tp4_exl3",
		  { "--concurrency=multiple", "--batch_rows=8,8,12,12,16,24",
		    "--batch_verifiers=1,2,2,4,4,4" },
		  DS41F_MENU_MAPS,
		  test_menu_of_four },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--batch_rows=8,8,12", "--batch_verifiers=1,2,2" },
		  DS41F_MENU_FITQ2,
		  test_menu_of_two },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--batch_rows=8,8,8,14", "--batch_verifiers=1,2,4,4" },
		  DS41F_MENU_FITQ2,
		  NULL },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--session_slots=16", "--batch_rows=16",
		    "--batch_verifiers=16" },
		  DS41F_MENU_FITQ2,
		  NULL },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--session_slots=16",
		    "--batch_rows=8,8,8,12,16,24,32,32,48,64",
		    "--batch_verifiers=1,2,4,4,4,4,8,16,16,16" },
		  DS41F_MENU_FITQ2,
		  NULL },
		{ "tp4_exl3",
		  { "--concurrency=multiple", "--batch_rows=8,12",
		    "--batch_verifiers=2,4" },
		  DS41F_MENU_MAPS,
		  test_menu_inside },
		{ "tp4_exl3",
		  { "--concurrency=multiple", "--batch_rows=8",
		    "--batch_verifiers=1" },
		  DS41F_MENU_MAPS,
		  NULL },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const struct ds41f_batch_menu *const menu =
			&ds41f_batch_menus[cases[index].menu];
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0) {
			bool right = words_parse("serve", cases[index].split,
						 cases[index].words);
			for (uint32_t place = 0; place < TEST_MENU_PLACES &&
						 place < PROGRAM_BATCH_COSTS;
			     place++)
				right = right &&
					batch_step_us[place] ==
						(cases[index].places == NULL ?
							 0u :
							 menu->step_us
								 [cases[index].places
									  [place]]) &&
					(cases[index].places == NULL ||
					 batch_rows[place] ==
						 menu->rows[cases[index].places
								    [place]]);
			_exit(right ? 0 : 1);
		}
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(stderr, "failed BATCH menu: %s, %zu\n",
				      cases[index].split, index);
		passed = case_passed && passed;
	}
	return passed;
}

/* One fresh parse per side. Compare every settled table entry, including list tails and options the
 * commands left unset. The three independent split tunings are pinned on both sides of the timed recipe. */
#define FRONT_CARD "--tp_sum_card=2"
#define FRONT_FAST "--exactness=fast"
#define FRONT_WIDE "--wide_rows=4096"
#define FRONT_SPLIT \
	"--tp_engram_split=1 --exl3_expert_rotation=4 --tp_split_overlap=5"
#define FRONT_FIFTH FRONT_SPLIT " --tp_sum_1024=1 --tp_router_gather_rows=4096"
#define FRONT_MATH "--prefill_fast_math=61 --prefill_join_tail=3"
#define FRONT_TUNING \
	"--prompt_products=25 --fitq2_fast=239 --tp_chunk_kernels=15"
#define FRONT_LOG \
	"axes from exactness=fast: --wide_rows --prefill_fast_math --prefill_join_tail\n"
#define FRONT_DROP \
	"axes from exactness=fast: --prefill_fast_math (dropped bit 32 for narrower --wide_rows)\n"
#define FRONT_TABLE_BYTES 32768u
#define FRONT_LINE_BYTES 1024u

struct front_case {
	const char *brief, *full, *source;
};

static bool front_parse(const char *command, const struct gpu_split *split,
			const struct front_case *test, bool full, char *settled)
{
	const bool capture = strcmp(command, "capture") == 0;
	const bool serve = strcmp(command, "serve") == 0;
	const bool card = strstr(test->brief, "--tp_sum_card=") != NULL;
	char line[FRONT_LINE_BYTES];
	const bool refused = test->full == NULL;
	const int length = snprintf(
		line, sizeof(line),
		"anemone %s --placement=%s %s %s %s %s %s %s tables weights",
		command, split->name,
		split->weights_family == WEIGHTS_FITQ2 ? FITQ2_FOLDER : "",
		full ? test->full : test->brief,
		full && card && !capture ? "--concurrency=multiple" : "",
		full ? "--context_tokens=1048576" : "",
		full && serve &&
				strstr(test->brief, "--session_slots=") ==
					NULL ?
			"--session_slots=max" :
			"",
		capture ?
			"--capture_golden=golden --capture_cases=keys.txt --capture_out=out" :
		serve ? "" :
			"messages");
	if (length < 0 || (size_t)length >= sizeof(line))
		return false;
	char *arguments[TEST_ARGUMENT_CAPACITY], *save = NULL;
	int count = 0;
	for (char *word = strtok_r(line, " ", &save); word != NULL;
	     word = strtok_r(NULL, " ", &save))
		arguments[count++] = word;
	struct axis_arguments_record expanded = { 0 };
	if (!axis_expand(count, arguments, &expanded))
		return refused;
	parse_given_words(count, arguments);
	if (refused)
		return !parse_arguments(expanded.count, expanded.values);
	FILE *const table = fmemopen(settled, FRONT_TABLE_BYTES, "w");
	if (table == NULL ||
	    !parse_arguments_table(expanded.count, expanded.values, table) ||
	    fclose(table) != 0)
		return false;
	if (capture && (batch_rows[0] != 0 || session_slots != 1u))
		return false;
	char log[TEST_LOG_CAPACITY];
	FILE *const out = fmemopen(log, sizeof(log), "w");
	if (out == NULL)
		return false;
	axis_log(&expanded, out);
	if (fclose(out) != 0)
		return false;
	const char *const source = strstr(log, "axes from exactness=fast:");
	const char *const expected = full ? NULL : test->source;
	return expected == NULL ?
		       source == NULL :
		       source != NULL &&
			       strncmp(source, expected, strlen(expected)) ==
				       0 &&
			       strstr(source + 1,
				      "axes from exactness=fast:") == NULL;
}

static bool front_pair(const char *command, const struct gpu_split *split,
		       const struct front_case *test)
{
	char (*const tables)[FRONT_TABLE_BYTES] =
		mmap(NULL, (size_t)TEST_ROW_SIDES * FRONT_TABLE_BYTES,
		     PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (tables == MAP_FAILED)
		return false;
	bool passed = true;
	const unsigned sides = test->full != NULL ? TEST_ROW_SIDES : 1u;
	for (unsigned side = 0; side < sides; side++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(front_parse(command, split, test, side != 0,
					  tables[side]) ?
				      0 :
				      1);
		int status = 0;
		passed = child > 0 && waitpid(child, &status, 0) == child &&
			 WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
			 passed;
	}
	if (test->full != NULL)
		passed = passed && tables[0][0] != '\0' &&
			 strcmp(tables[0], tables[1]) == 0;
	if (!passed)
		(void)fprintf(stderr, "failed settled options: %s %s %s\n",
			      command, split->name, test->brief);
	(void)munmap(tables, (size_t)TEST_ROW_SIDES * FRONT_TABLE_BYTES);
	return passed;
}

static bool front_cases(void)
{
	static const struct front_case cases[] = {
		{ "", "--exactness=balanced", NULL },
		{ FRONT_CARD " --tp_engram_split=0", NULL, NULL },
		{ FRONT_CARD " --tp_split_least_rows=2048", NULL, NULL },
		{ FRONT_CARD " --wide_rows=1024", NULL, NULL },
		{ "--wide_rows=2048 " FRONT_FAST " --prefill_join_tail=3", NULL,
		  NULL },
		{ FRONT_FAST " --prefill_fast_math=8", NULL, NULL },
		{ FRONT_CARD " --exactness=balanced",
		  FRONT_CARD " " FRONT_WIDE " " FRONT_FIFTH, NULL },
		{ FRONT_CARD, FRONT_CARD " " FRONT_WIDE " " FRONT_FIFTH, NULL },
		{ FRONT_FAST,
		  FRONT_WIDE " --prefill_fast_math=49 --prefill_join_tail=3",
		  FRONT_LOG },
		{ FRONT_CARD " " FRONT_FAST,
		  FRONT_CARD " " FRONT_WIDE " " FRONT_FIFTH " " FRONT_MATH,
		  FRONT_LOG },
		{ FRONT_TUNING " " FRONT_FAST " " FRONT_CARD,
		  FRONT_TUNING " " FRONT_CARD " " FRONT_WIDE " " FRONT_FIFTH
			       " " FRONT_MATH,
		  FRONT_LOG },
		{ "--wide_rows=2048 " FRONT_FAST " --tp_sum_card=4",
		  "--tp_sum_card=4 --wide_rows=2048 " FRONT_FIFTH
		  " --prefill_fast_math=29",
		  FRONT_DROP },
		{ FRONT_FAST " --wide_rows=2048",
		  "--wide_rows=2048 --prefill_fast_math=17", FRONT_DROP },
		{ "--tp_sum_1024=0 --prefill_join_tail=0 " FRONT_CARD
		  " " FRONT_FAST
		  " --tp_router_gather_rows=1024 --prefill_fast_math=0",
		  FRONT_CARD " " FRONT_WIDE " " FRONT_SPLIT
			     " --tp_sum_1024=0 --tp_router_gather_rows=1024",
		  "axes from exactness=fast: --wide_rows\n" },
		{ FRONT_FAST " --category=code",
		  "--category=code --fitq_decode_integer_sums=5 " FRONT_WIDE
		  " --prefill_fast_math=49 --prefill_join_tail=3",
		  "axes from exactness=fast: --fitq_decode_integer_sums --wide_rows"
		  " --prefill_fast_math --prefill_join_tail\n" }
	};
	static const char *const commands[] = { "serve", "generate",
						"capture" };
	bool passed = true;
	const struct gpu_split *const own = &gpu_splits[GPU_SPLIT_TP4_FITQ2];
	for (size_t at = 0; at < sizeof(commands) / sizeof(commands[0]); at++) {
		for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
		     index++)
			passed = front_pair(commands[at], own, &cases[index]) &&
				 passed;
		for (unsigned id = 0; id < GPU_SPLITS; id++) {
			const struct gpu_split *const other = &gpu_splits[id];
			if (other == own)
				continue;
			const bool no_axes =
				id == GPU_SPLIT_TP5 ||
				id == GPU_SPLIT_TP2_PP2_PRO ||
				id == GPU_SPLIT_TP2_SINGLE_SINGLE_PRO;
			const struct front_case fast = {
				FRONT_FAST,
				no_axes		    ? NULL :
				id == GPU_SPLIT_PP5 ? "--attention_pool_fp4=1" :
						      "",
				id == GPU_SPLIT_PP5 ?
					"axes from exactness=fast: --attention_pool_fp4\n" :
					NULL
			};
			const struct front_case card = { FRONT_CARD, NULL,
							 NULL };
			passed = front_pair(commands[at], other, &fast) &&
				 passed;
			passed = front_pair(commands[at], other, &card) &&
				 passed;
		}
	}
	static const struct front_case four = {
		FRONT_CARD " " FRONT_FAST " --session_slots=4",
		FRONT_CARD " " FRONT_WIDE " " FRONT_FIFTH " " FRONT_MATH
			   " --session_slots=4",
		FRONT_LOG
	};
	static const struct front_case multiple = { FRONT_CARD
						    " --concurrency=multiple",
						    NULL, NULL };
	return front_pair("serve", own, &four) &&
	       front_pair("capture", own, &multiple) && passed;
}

/* --prefill_tail_rows where a serve does not give it: the widest tail on TP4_FITQ2's BATCH at both chunk widths and
 * with thin steps of long wide rows, two 64-row chunks on the other BATCH serves; the front's tail programs follow the
 * value taken. --prefill_decode_share: TP4_FITQ2's own on its BATCH, focus=decode's too, less with focus=prefill and
 * ttft; the engine's on its thin steps whatever the focus, and on the other splits' serves of several sessions.
 * --prefill_decode_rows: BATCH's 1,024 whatever the focus and the wide rows, the wide rows themselves on thin steps. A
 * given value wins. Each parse in a child. */
#define TEST_SUM_CARD 2u
#define TEST_FOCUS_DECODE_SHARE 60u
#define TEST_FOCUS_PREFILL_SHARE 22u
#define TEST_FOCUS_SHARE "--prefill_focus_share=1"
static bool prompt_default_cases(void)
{
	static const struct {
		const char *split, *words[TEST_KNOB_WORDS];
		uint32_t tail_rows, front_tail, share, decode_rows;
		bool is_rerun; /* the balanced start's second pass: BATCH at the fit's wide rows */
	} cases[] = {
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--tp_sum_card=2",
		    "--wide_rows=2048", "--tp_sum_1024=1",
		    "--tp_engram_split=1" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--tp_sum_card=2",
		    "--wide_rows=4096", "--tp_engram_split=1",
		    "--prefill_fast_math=61" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--tp_router_gather_rows=4096", "--wide_rows=4096" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--tp_router_gather_rows=1024", "--wide_rows=2048" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--wide_rows=4096" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", TEST_FOCUS_SHARE,
		    "--focus=decode", "--prefill_decode_share=20" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", TEST_FOCUS_SHARE,
		    "--focus=decode", "--prefill_decode_share=0" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  0,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=balanced", TEST_FOCUS_SHARE,
		    "--focus=decode" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  true },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=single", TEST_FOCUS_SHARE },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_FOCUS_SHARE,
		  TEST_THIN_WIDE_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=single", TEST_FOCUS_SHARE,
		    "--focus=decode" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_DECODE_SHARE,
		  TEST_THIN_WIDE_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", TEST_FOCUS_SHARE,
		    "--focus=prefill" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_PREFILL_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", TEST_FOCUS_SHARE,
		    "--focus=decode" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", TEST_FOCUS_SHARE },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_FOCUS_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--wide_rows=2048" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_tail_rows=128" },
		  DS41F_TAIL_PROGRAM_ROWS,
		  1u,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_tail_rows=0" },
		  0u,
		  0u,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--focus=decode" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_decode_share=20" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--focus=prefill" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_PREFILL_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--focus=ttft" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_PREFILL_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=balanced", "--focus=ttft" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  TEST_FOCUS_PREFILL_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  true },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=balanced" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  true },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--focus=prefill",
		    "--prefill_decode_share=20" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--session_slots=8", "--focus=prefill" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  TEST_THIN_WIDE_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--session_slots=8" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  TEST_THIN_WIDE_ROWS,
		  false },
		{ "tp4_fitq",
		  { "--concurrency=multiple" },
		  DS41F_TAIL_PROGRAM_ROWS,
		  1u,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_exl3",
		  { "--concurrency=multiple" },
		  DS41F_TAIL_PROGRAM_ROWS,
		  1u,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_exl3",
		  { "--concurrency=single", "--wide_rows=2048" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  TEST_THIN_WIDE_ROWS,
		  false },
		/* no focus moves the rows beside users: not beside the user's wide rows, nor beside the fit's */
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple", "--focus=decode",
		    "--wide_rows=2048" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=balanced", "--focus=decode" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  DS41F_FITQ2_DECODE_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  true },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=single", "--focus=decode" },
		  DS41F_TAIL_WIDEST_ROWS,
		  FRONT_TAIL_ALL,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  TEST_THIN_WIDE_ROWS,
		  false },
		{ "tp4_fitq",
		  { "--concurrency=multiple", "--focus=decode",
		    "--wide_rows=2048" },
		  DS41F_TAIL_PROGRAM_ROWS,
		  1u,
		  PREFILL_DECODE_DEFAULT_SHARE,
		  PREFILL_DECODE_DEFAULT_ROWS,
		  false },
		{ "pp5_fitq2", { FITQ2_FOLDER }, 0u, 0u, 0u, 0u, false },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0) {
			uint32_t sum_card = UINT32_MAX;
			uint32_t gather_rows =
				strcmp(cases[index].split, "tp4_fitq2") == 0 ?
					DS41F_TP_SPLIT_MOST_ROWS :
					DS41F_ROUTER_GATHER_ROWS_DEFAULT;
			uint32_t small = 0;
			for (size_t word = 0; word < TEST_KNOB_WORDS &&
					      cases[index].words[word] != NULL;
			     word++) {
				const char *const arg =
					cases[index].words[word];
				if (strcmp(arg, "--tp_sum_1024=1") == 0)
					small = 1;
				if (strcmp(arg, "--tp_sum_card=2") == 0) {
					sum_card = TEST_SUM_CARD;
					gather_rows = DS41F_TP_LARGE_ROWS;
					small = 1;
				}
				if (strcmp(arg,
					   "--tp_router_gather_rows=4096") == 0)
					gather_rows = DS41F_TP_LARGE_ROWS;
				if (strcmp(arg,
					   "--tp_router_gather_rows=1024") == 0)
					gather_rows =
						DS41F_ROUTER_GATHER_ROWS_DEFAULT;
			}
			if (cases[index].is_rerun)
				axis_batch_oracle(true, false);
			_exit(words_parse("serve", cases[index].split,
					  cases[index].words) &&
					      ds41f_tp_sum_card == sum_card &&
					      ds41f_tp_sum_1024 == small &&
					      ds41f_tp_router_gather_rows ==
						      gather_rows &&
					      prefill_tail_rows ==
						      cases[index].tail_rows &&
					      prefill_front_tail ==
						      cases[index].front_tail &&
					      prefill_decode_share ==
						      cases[index].share &&
					      prefill_decode_rows ==
						      cases[index].decode_rows ?
				      0 :
				      1);
		}
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(
				stderr,
				"failed tail, share or decode rows default: %s case %zu\n",
				cases[index].split, index);
		passed = case_passed && passed;
	}
	return passed;
}

/* A command's words on a split, taken with that --exl3_prefill_form or refused, a knob named with what it needs. */
struct knob_case {
	const char *split, *words[TEST_KNOB_WORDS];
	uint32_t form;
	const char *needs; /* in the refusal; NULL: the command is taken */
	const char *
		knob; /* that the refusal names; a command that is taken: NULL, or its form is not looked at */
};

static const char *knob_command = "serve"; /* the cases' */
static int knob_case_child(const struct knob_case *test)
{
	FILE *const diagnostic = tmpfile();
	if (diagnostic == NULL ||
	    dup2(fileno(diagnostic), STDERR_FILENO) != STDERR_FILENO)
		return 1;
	const bool taken = words_parse(knob_command, test->split, test->words);
	(void)fflush(stderr);
	char text[TEST_LOG_CAPACITY] = "";
	const bool read = fseek(diagnostic, 0L, SEEK_SET) == 0 &&
			  fread(text, 1u, sizeof(text) - 1u, diagnostic) != 0;
	if (test->needs == NULL)
		return taken && (test->knob != NULL ||
				 ds41f_exl3_prefill_form == test->form) ?
			       0 :
			       1;
	return !taken && read && strstr(text, test->knob) != NULL &&
			       strstr(text, test->needs) != NULL ?
		       0 :
		       1;
}

static bool knobs_taken_or_refused(const struct knob_case *cases, size_t count,
				   const char *what)
{
	bool passed = true;
	for (size_t index = 0; index < count; index++) {
		const pid_t child = fork();
		if (child == 0)
			_exit(knob_case_child(&cases[index]));
		int status = 0;
		const bool good = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		axis_cases_run++;
		if (!good)
			(void)fprintf(stderr, "failed %s: %s case %zu\n", what,
				      cases[index].split, index);
		passed = good && passed;
	}
	return passed;
}

/* Check the diagnostic as well as the refusal. A split-specific switch still names its split at its off value. */
static bool experiment_split_cases(void)
{
	static const struct knob_case cases[] = {
		{ "tp4_pro",
		  { "--draft_lone_rounds=0" },
		  0,
		  "pipeline",
		  "--draft_lone_rounds" },
		{ "tp4_pro",
		  { "--draft_lone_rounds=1" },
		  0,
		  "pipeline",
		  "--draft_lone_rounds" },
		{ "tp4_pro",
		  { "--lane_more_steps_from=0" },
		  0,
		  "pipeline",
		  "--lane_more_steps_from" },
		{ "tp4_pro",
		  { "--lane_more_steps_from=1" },
		  0,
		  "pipeline",
		  "--lane_more_steps_from" },
		{ "pp5",
		  { "--pair_target_rows=8" },
		  0,
		  "PP5_FITQ2",
		  "--pair_target_rows" },
		{ "pp5",
		  { "--pair_target_rows=16" },
		  0,
		  "PP5_FITQ2",
		  "--pair_target_rows" },
		{ "pp5_fitq2",
		  { FITQ2_FOLDER, "--pair_target_rows=16",
		    "--cmp_order=relaxed" },
		  0,
		  "--cmp_order=reference",
		  "--pair_target_rows" },
		{ "pp4_fitq2",
		  { FITQ2_FOLDER, "--pair_target_rows=16",
		    "--cmp_order=relaxed" },
		  0,
		  "--cmp_order=reference",
		  "--pair_target_rows" },
		{ "tp4_pro",
		  { "--prefill_chat_turns=0" },
		  0,
		  "mixed chunks",
		  "--prefill_chat_turns" },
		{ "tp4_pro",
		  { "--prefill_chat_turns=1" },
		  0,
		  "mixed chunks",
		  "--prefill_chat_turns" },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--tp_sum_1024=1" },
		  0,
		  "--tp_sum_card",
		  "--tp_sum_1024" },
		{ "pp5",
		  { "--tp_sum_card=2" },
		  0,
		  "TP4_FITQ2",
		  "--tp_sum_card" },
		{ "tp4_exl3",
		  { "--tp_router_gather_rows=4096" },
		  0,
		  "above 2048",
		  "--tp_router_gather_rows" },
		{ "tp4_pro",
		  { "--core_row_blocks=4" },
		  0,
		  "pipeline",
		  "--core_row_blocks" },
		{ "pp5",
		  { "--tp_chunk_kernels=0" },
		  0,
		  "TP4_FITQ2",
		  "--tp_chunk_kernels" },
		{ "pp5",
		  { "--tp_chunk_kernels=3" },
		  0,
		  "TP4_FITQ2",
		  "--tp_chunk_kernels" },
		{ "pp5",
		  { "--prefill_focus_share=0" },
		  0,
		  "focus",
		  "--prefill_focus_share" },
		{ "pp5",
		  { "--prefill_focus_share=1" },
		  0,
		  "focus",
		  "--prefill_focus_share" },
	};
	return knobs_taken_or_refused(cases, sizeof(cases) / sizeof(cases[0]),
				      "experiment split");
}

/* What TP4_FITQ2's one set of expert launches does not take is refused at the parse, the knob named. */
static bool fitq2_launch_cases(void)
{
	static const char folder[] = FITQ2_FOLDER,
			  rotation[] = "--exl3_expert_rotation",
			  one_set[] = "has no other experts",
			  bits[] = "a sum of 1, 2, 4, 8, 32, 64 and 128",
			  lane[] = "--decode_lane=1",
			  turns[] = "--prefill_decode_share";
	static const struct knob_case cases[] = {
		{ "tp4_fitq2", { folder }, EXL3_TC_FORM_F16, NULL, NULL },
		{ "tp4_fitq2",
		  { folder, "--exl3_expert_rotation=0" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq2",
		  { folder, "--exl3_expert_rotation=3" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq2",
		  { folder, "--exl3_expert_rotation=4" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq2",
		  { folder, "--exl3_expert_rotation=1" },
		  EXL3_TC_FORM_F16,
		  "0, 3 or 4",
		  rotation },
		{ "tp4_fitq2",
		  { folder, "--exl3_expert_rotation=2" },
		  EXL3_TC_FORM_F16,
		  "0, 3 or 4",
		  rotation },
		{ "tp4_fitq2",
		  { folder, "--fitq2_fast=239" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "pp5_fitq2",
		  { folder, "--fitq2_fast=239" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "pp4_fitq2",
		  { folder, "--fitq2_fast=239" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq2",
		  { folder, "--prefill_fast_math=16", "--tp_chunk_kernels=14" },
		  EXL3_TC_FORM_F16,
		  "16 needs",
		  "--prefill_fast_math" },
		{ "tp4_fitq2",
		  { folder, "--prefill_fast_math=16", "--core_softmax_once=0" },
		  EXL3_TC_FORM_F16,
		  "16 needs",
		  "--prefill_fast_math" },
		{ "tp4_fitq2",
		  { folder, "--prefill_fast_math=16", "--core_row_blocks=0" },
		  EXL3_TC_FORM_F16,
		  "16 needs",
		  "--prefill_fast_math" },
		{ "tp4_fitq2",
		  { folder, "--prefill_fast_math=16", "--tp_chunk_kernels=1" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq2",
		  { folder, "--fitq2_fast=144" },
		  EXL3_TC_FORM_F16,
		  bits,
		  "--fitq2_fast" },
		/* 16 is no bit of the sum, alone or beside the default ones */
		{ "tp4_fitq2",
		  { folder, "--fitq2_fast=16" },
		  EXL3_TC_FORM_F16,
		  bits,
		  "--fitq2_fast" },
		{ "pp5_fitq2",
		  { folder, "--fitq2_fast=59" },
		  EXL3_TC_FORM_F16,
		  bits,
		  "--fitq2_fast" },
		{ "pp5_fitq2",
		  { folder, "--fitq2_fast=111" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq2",
		  { folder, "--exl3_tc_moe=0" },
		  EXL3_TC_FORM_F16,
		  one_set,
		  "--placement" },
		{ "tp4_fitq2",
		  { folder, "--tp_wire_bf16=0" },
		  EXL3_TC_FORM_F16,
		  one_set,
		  "--placement" },
		{ "tp4_fitq2",
		  { NULL },
		  EXL3_TC_FORM_F16,
		  "give --fitq2_dir",
		  "--placement" },
		{ "tp4_fitq2",
		  { folder, lane },
		  EXL3_TC_FORM_F16,
		  turns,
		  "--decode_lane" },
		{ "tp4_fitq", { lane }, EXL3_TC_FORM_F16, NULL, NULL },
		{ "pp5_fitq2", { folder, lane }, EXL3_TC_FORM_F16, NULL, NULL },
		{ "pp5_fitq2", { folder }, EXL3_TC_FORM_F16, NULL, NULL },
		{ "pp5",
		  { folder },
		  EXL3_TC_FORM_F16,
		  "pp5_fitq2",
		  "--fitq2_dir" },
	};
	return knobs_taken_or_refused(cases, sizeof(cases) / sizeof(cases[0]),
				      "FITQ 2.0 launches");
}

/* PP5_FITQ2 --concurrency=multiple has the steps in flight of its start without an axis, whatever the focus, and
 * with them the users from whom a step takes several. A given depth stands, and PP5_A4NX, whose rows it takes, keeps
 * theirs. */
static bool several_users_depth_cases(void)
{
	static const char multiple[] = "--concurrency=multiple";
	enum { GIVEN_STEPS = 6, ROW_STEPS = 8 };
	static const struct {
		const char *word;
		uint32_t steps;
	} depths[] = {
		{ NULL, DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS },
		{ "--pipeline_steps=6", GIVEN_STEPS },
	};
	bool passed = true;
	for (size_t at = 0; at < sizeof(depths) / sizeof(depths[0]); at++)
		for (size_t focus = 0; focus < TEST_FOCUSES; focus++) {
			const char *const words[TEST_KNOB_WORDS] = {
				FITQ2_FOLDER, multiple,
				focus != 0 ? test_focuses[focus] :
					     "--session_slots=max",
				depths[at].word
			};
			axis_cases_run++;
			const pid_t child = fork();
			if (child == 0)
				_exit(words_parse("serve", "pp5_fitq2",
						  words) &&
						      pipeline_steps ==
							      depths[at].steps &&
						      ds41f_pair_users_from ==
							      DS41F_PP5_FITQ2_PAIR_USERS &&
						      ds41f_lane_pair_users_from ==
							      DS41F_PP5_FITQ2_LANE_USERS ?
					      0 :
					      1);
			int status = 0;
			if (child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0)
				continue;
			(void)fprintf(
				stderr,
				"failed several users' depth: focus %zu, depth %" PRIu32
				"\n",
				focus, depths[at].steps);
			passed = false;
		}
	return focus_knob_case("pp5_fitq2", FITQ2_FOLDER, NULL, &pipeline_steps,
			       depths[0].steps, false) &&
	       focus_knob_case("pp5_a4nx", multiple, NULL, &pipeline_steps,
			       ROW_STEPS, false) &&
	       passed;
}

/* What asks for other weights than a split serves, or for sums it has not, is refused by serve, generate and load, the
 * knob named. Where there is an off word (0), it is taken everywhere. */
static bool misplaced_knob_cases(void)
{
	static const struct {
		const char *word, *off, *knob, *needs;
		bool on_tensor_splits;
	} knobs[] = {
		{ "--fitq2_original_from=32", NULL, "--fitq2_original_from",
		  "no other split reads", false },
		{ "--fitq2_original_from=40", NULL, "--fitq2_original_from",
		  "no other split reads", false },
		{ "--fitq2_dense=3", "--fitq2_dense=0", "--fitq2_dense",
		  "no other split reads", false },
		{ "--fitq2_tables=1", "--fitq2_tables=0", "--fitq2_tables",
		  "no other split reads", false },
		{ "--tp_ring_live_rows=1", "--tp_ring_live_rows=0",
		  "--tp_ring_live_rows", "a pipeline has no sums", true },
	};
	static const struct {
		const char *split;
		bool is_tensor, has_folder;
		const char *needs[TEST_KNOB_WORDS - 1u]; /* to load */
	} splits[] = {
		{ "pp5", false, false, { NULL } },
		{ "pp5_a4nx", false, false, { NULL } },
		{ "tp4_pro", true, false, { NULL } },
		{ "tp4_exl3", true, false, { NULL } },
		{ "tp4_a4nx", true, false, { NULL } },
		{ "tp4_fitq", true, false, { NULL } },
		{ "pp5_fitq2", false, true, { FITQ2_FOLDER } },
		{ "pp4_fitq2", false, true, { FITQ2_FOLDER } },
		{ "tp4_fitq2",
		  true,
		  true,
		  { FITQ2_FOLDER, "--tp_wire_bf16=1", "--exl3_tc_moe=1" } },
	};
	static const char *const commands[] = { "serve", "generate", "load" };
	bool passed = true;
	for (size_t knob = 0; knob < sizeof(knobs) / sizeof(knobs[0]); knob++)
		for (size_t at = 0; at < sizeof(splits) / sizeof(splits[0]);
		     at++) {
			const bool taken = knobs[knob].on_tensor_splits ?
						   splits[at].is_tensor :
						   splits[at].has_folder;
			for (size_t command = 0;
			     command < sizeof(commands) / sizeof(commands[0]);
			     command++) {
				struct knob_case given = {
					.split = splits[at].split,
					.words = { knobs[knob].word },
					.needs = taken ? NULL :
							 knobs[knob].needs,
					.knob = knobs[knob].knob
				};
				for (size_t word = 1; word < TEST_KNOB_WORDS;
				     word++)
					given.words[word] =
						splits[at].needs[word - 1u];
				struct knob_case off = given;
				off.words[0] = knobs[knob].off;
				off.needs = NULL;
				knob_command = commands[command];
				passed = knobs_taken_or_refused(
						 &given, 1u, given.words[0]) &&
					 (off.words[0] == NULL ||
					  knobs_taken_or_refused(
						  &off, 1u, off.words[0])) &&
					 passed;
			}
		}
	knob_command = commands[0];
	return passed;
}

/* The lane flies no more steps than its pipeline is deep, and that many the notice names: with four slots and two steps
 * three users share one beside a prompt, whatever --decode_lane is. */
static bool lane_notice_case(void)
{
	enum { SLOTS = 4, USERS = 3, STEPS = 2, LANE = 5 };
	static const struct engine_description_record description = {
		.session_slot_count = SLOTS, .lane_pair_users_from = USERS
	};
	char *text = NULL;
	size_t bytes = 0;
	FILE *const stream = open_memstream(&text, &bytes);
	if (stream == NULL)
		return false;
	const uint32_t before = pipeline_steps;
	pipeline_steps = STEPS;
	serve_pair_notices(stream, &description, LINEAR_MAXIMUM_ROWS, 0,
			   SHARED_STEP_LEAST_USERS, LANE);
	pipeline_steps = before;
	axis_cases_run++;
	const bool passed =
		fclose(stream) == 0 && text != NULL &&
		strstr(text,
		       "from 3 users who write answers on, 2 in flight at most then") !=
			NULL;
	free(text);
	return passed;
}

/* A word which selects no program is named at startup. Active controls and implicit defaults stay quiet. */
static bool idle_step_cases(void)
{
	static const struct {
		const char *split, *words[TEST_KNOB_WORDS], *notice;
	} cases[] = {
		{ "tp4_exl3",
		  { "--pair_max_users=2" },
		  "--pair_max_users=2 without effect" },
		{ "pp5",
		  { "--pair_max_users=3" },
		  "--pair_max_users=3 without effect" },
		{ "pp5",
		  { "--pair_draft_top1=1" },
		  "--pair_draft_top1=1 without effect" },
		{ "pp5",
		  { "--step_shell_kernels=1" },
		  "--step_shell_kernels=1 without effect" },
		{ "pp5", { "--step_shell_kernels=32" }, NULL },
		{ "pp5",
		  { "--step_shell_kernels=33" },
		  "--step_shell_kernels=33 without effect in part: a pipeline" },
		{ "tp4_pro",
		  { "--step_shell_kernels=32" },
		  "--step_shell_kernels=32 without effect: a tensor split" },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--step_shell_kernels=32" },
		  "--step_shell_kernels=32 without effect: bit 32" },
		{ "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--step_shell_kernels=33" },
		  "--step_shell_kernels=33 without effect in part: bit 32" },
		{ "pp5", { "--pair_users_from=5", "--pair_max_users=3" }, NULL },
		{ "pp5",
		  { "--session_slots=8", "--pair_users_from=32",
		    "--decode_lane=0", "--pair_max_users=3" },
		  "--pair_max_users=3 without effect" },
		{ "pp5",
		  { "--session_slots=8", "--pair_users_from=32",
		    "--decode_lane=0", "--pair_draft_top1=1" },
		  "--pair_draft_top1=1 without effect" },
		{ "pp5",
		  { "--session_slots=8", "--lane_pair_users_from=32",
		    "--pair_draft_top1=1" },
		  "--pair_draft_top1=1 without effect" },
		{ "pp5",
		  { "--session_slots=8", "--lane_pair_users_from=8",
		    "--pair_max_users=3" },
		  "--pair_max_users=3 without effect" },
		{ "pp5",
		  { "--session_slots=8", "--lane_pair_users_from=7",
		    "--pair_max_users=3" },
		  NULL },
		{ "pp5",
		  { "--session_slots=8", "--pair_users_from=7",
		    "--draft_policy=3", "--pair_max_users=3" },
		  "--pair_max_users=3 without effect" },
		{ "pp5",
		  { "--session_slots=8", "--pair_users_from=7",
		    "--draft_policy=3", "--pair_draft_top1=1" },
		  "--pair_draft_top1=1 without effect" },
		{ "pp5_fitq2", { FITQ2_FOLDER, "--session_slots=1" }, NULL }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0) {
			if (!words_parse("serve", cases[index].split,
					 cases[index].words))
				_exit(1);
			char *text = NULL;
			size_t bytes = 0;
			FILE *const stream = open_memstream(&text, &bytes);
			if (stream == NULL)
				_exit(1);
			const struct engine_option_values values =
				engine_values();
			const bool started = model_options()->startup_status(
				&values, stream, stderr);
			/* The fitted queues. An adaptive draft leaves no shared program. */
			pipeline_steps = TEST_BANKED_PIPELINE_STEPS;
			const bool adaptive = draft_policy.depth_policy ==
					      DRAFT_DEPTH_ADAPTIVE;
			const struct engine_description_record description = {
				.session_slot_count = TEST_BATCH_SESSIONS,
				.pair_users_from =
					adaptive ? 0 : ds41f_pair_users_from,
				.lane_pair_users_from =
					adaptive ? 0 :
						   ds41f_lane_pair_users_from,
				.lane_pair_steps = ds41f_lane_pair_steps
			};
			serve_pair_notices(stream, &description,
					   LINEAR_MAXIMUM_ROWS,
					   ds41f_pair_max_users,
					   ds41f_pair_max_users,
					   ds41f_decode_lane);
			const char *const notice = cases[index].notice;
			const bool good =
				fclose(stream) == 0 && started &&
				text != NULL &&
				(notice != NULL ?
					 strstr(text, notice) != NULL :
					 strstr(text, "without effect") ==
						 NULL);
			free(text);
			_exit(good ? 0 : 1);
		}
		int status = 0;
		if (child <= 0 || waitpid(child, &status, 0) != child ||
		    !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
			(void)fprintf(stderr,
				      "failed idle step notice: case %zu\n",
				      index);
			passed = false;
		}
	}
	return passed;
}

/* What a FITQ 2.0 split prints of the axis row it takes from another split: its class at a start and its refusal of
 * exactness=exact name the split of the command, and neither gives a figure of the other's map. In a child. */
struct axis_text_case {
	const char *placement, *exactness, *words;
	bool is_refused;
};

static int axis_text_child(const struct axis_text_case *test)
{
	char program[] = "anemone", serve[] = "serve", folder[] = FITQ2_FOLDER,
	     tables[] = "tables", weights[] = "weights",
	     placement[TEST_PLACEMENT_BYTES], exactness[TEST_PLACEMENT_BYTES];
	(void)snprintf(placement, sizeof(placement), "%s", test->placement);
	(void)snprintf(exactness, sizeof(exactness), "%s", test->exactness);
	char *arguments[] = { program,	 serve,	 placement, folder,
			      exactness, tables, weights };
	FILE *const printed = tmpfile();
	if (printed == NULL ||
	    dup2(fileno(printed), STDERR_FILENO) != STDERR_FILENO)
		return 1;
	struct axis_arguments_record expanded = { 0 };
	const bool taken = axis_expand(sizeof(arguments) / sizeof(arguments[0]),
				       arguments, &expanded);
	if (taken)
		axis_log(&expanded, stderr);
	(void)fflush(stderr);
	char text[TEST_LOG_CAPACITY] = "";
	const bool read = fseek(printed, 0L, SEEK_SET) == 0 &&
			  fread(text, 1u, sizeof(text) - 1u, printed) != 0;
	return taken == !test->is_refused && read &&
			       strstr(text, test->words) != NULL &&
			       strchr(text, '%') == NULL ?
		       0 :
		       1;
}

static bool axis_text_cases(void)
{
	static const struct axis_text_case cases[] = {
		{ "--placement=tp4_fitq2", "--exactness=balanced",
		  "axes class=GPU split TP4_FITQ2: lossy", false },
		{ "--placement=pp5_fitq2", "--exactness=balanced",
		  "axes class=GPU split PP5_FITQ2: lossy", false },
		{ "--placement=pp4_fitq2", "--exactness=balanced",
		  "axes class=GPU split PP4_FITQ2: lossy", false },
		{ "--placement=pp4_fitq2", "--exactness=exact",
		  "axes refused: GPU split PP4_FITQ2 has no reference recipe",
		  true },
		{ "--placement=tp4_fitq2", "--exactness=exact",
		  "axes refused: GPU split TP4_FITQ2 has no reference recipe",
		  true },
		{ "--placement=pp5_fitq2", "--exactness=exact",
		  "axes refused: GPU split PP5_FITQ2 has no reference recipe",
		  true },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		const pid_t child = fork();
		if (child == 0)
			_exit(axis_text_child(&cases[index]));
		int status = 0;
		const bool good = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		axis_cases_run++;
		if (!good)
			(void)fprintf(stderr, "failed axis text: %s %s\n",
				      cases[index].placement,
				      cases[index].exactness);
		passed = good && passed;
	}
	return passed;
}

/* --exl3_prefill_form=1 on TP4_EXL3 with the tensor-core MoE and no rotation by expert; anywhere else it is refused
 * with what it needs, and 0, the default, starts everywhere. */
static bool exl3_prefill_form_cases(void)
{
	static const char form[] = "--exl3_prefill_form",
			  given[] = "--exl3_prefill_form=1",
			  alone[] = "TP4_EXL3's alone",
			  tensor_core[] =
				  "--tp_wire_bf16=1 and --exl3_tc_moe=1",
			  rotation[] = "--exl3_expert_rotation=0, 3 or 4";
	static const struct knob_case cases[] = {
		{ "tp4_exl3", { NULL }, EXL3_TC_FORM_F16, NULL, NULL },
		{ "tp4_exl3", { given }, EXL3_TC_FORM_I8X2, NULL, NULL },
		{ "tp4_exl3",
		  { given, "--exl3_expert_rotation=0" },
		  EXL3_TC_FORM_I8X2,
		  NULL,
		  NULL },
		{ "tp4_exl3",
		  { given, "--exl3_expert_rotation=1" },
		  EXL3_TC_FORM_I8X2,
		  rotation,
		  form },
		{ "tp4_exl3",
		  { given, "--exl3_tc_moe=0" },
		  EXL3_TC_FORM_I8X2,
		  tensor_core,
		  form },
		{ "tp4_exl3",
		  { given, "--tp_wire_bf16=0" },
		  EXL3_TC_FORM_I8X2,
		  tensor_core,
		  form },
		{ "tp4_exl3",
		  { "--exl3_prefill_form=0", "--exl3_tc_moe=0" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
		{ "tp4_fitq", { given }, EXL3_TC_FORM_I8X2, alone, form },
		{ "tp4_a4nx", { given }, EXL3_TC_FORM_I8X2, alone, form },
		{ "tp4_pro", { given }, EXL3_TC_FORM_I8X2, alone, form },
		{ "pp5", { given }, EXL3_TC_FORM_I8X2, alone, form },
		{ "pp5",
		  { "--exl3_prefill_form=0" },
		  EXL3_TC_FORM_F16,
		  NULL,
		  NULL },
	};
	return knobs_taken_or_refused(cases, sizeof(cases) / sizeof(cases[0]),
				      "EXL3 prefill form");
}

/* --head_screen: 1 for PP5's and PP5_FITQ2's serve beside the draft's heads and embedding by codes, 0 where one of them
 * is not there or there is no draft on the cards, and on every other split; a given value wins. A capture reads whole
 * logits: 0 there, 1 refused. Each parse in a child. */
#define CAPTURE_WORDS                                          \
	"--capture_golden=golden", "--capture_cases=keys.txt", \
		"--capture_out=out"
static bool head_screen_cases(void)
{
	static const struct {
		const char *split, *words[TEST_KNOB_WORDS];
		uint32_t is_screened;
		bool is_capture, is_refused;
	} cases[] = {
		{ "pp5", { NULL }, 1u, false, false },
		{ "pp5", { "--head_screen=0" }, 0u, false, false },
		{ "pp5", { "--draft_quantized_head=0" }, 0u, false, false },
		{ "pp5", { "--draft_quantized_embedding=0" }, 0u, false, false },
		{ "pp5", { "--speculative=0" }, 0u, false, false },
		{ "pp5",
		  { "--draft_quantized_embedding=0", "--head_screen=1" },
		  1u,
		  false,
		  false },
		{ "pp5_fitq2", { FITQ2_FOLDER }, 1u, false, false },
		{ "pp5_fitq2",
		  { FITQ2_FOLDER, "--head_screen=0" },
		  0u,
		  false,
		  false },
		{ "pp5_fitq2",
		  { FITQ2_FOLDER, "--speculative=0" },
		  0u,
		  false,
		  false },
		{ "pp5_a4nx", { NULL }, 0u, false, false },
		{ "tp4_pro", { NULL }, 0u, false, false },
		{ "pp5", { CAPTURE_WORDS }, 0u, true, false },
		{ "pp5", { CAPTURE_WORDS, "--head_screen=1" }, 1u, true, true }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(words_parse(cases[index].is_capture ? "capture" :
								    "serve",
					  cases[index].split,
					  cases[index].words) !=
						      cases[index].is_refused &&
					      ds41f_head_screen ==
						      cases[index].is_screened ?
				      0 :
				      1);
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(stderr, "failed head screen: %s %s\n",
				      cases[index].split,
				      cases[index].words[0] != NULL ?
					      cases[index].words[0] :
					      "");
		passed = case_passed && passed;
	}
	return passed;
}

/* --prefill_taper: 1 for PP5's and PP5_FITQ2's serve with shared chunks at 1,024 rows, else 0; a given value wins.
 * Each parse in a child. */
static bool taper_cases(void)
{
	static const struct {
		const char *command, *split, *words[TEST_KNOB_WORDS];
		uint32_t taper;
	} cases[] = {
		{ "serve", "pp5", { NULL }, 1u },
		{ "serve", "pp5", { "--prefill_taper=0" }, 0u },
		{ "serve", "pp5", { "--prefill_shared_chunks=0" }, 0u },
		{ "serve", "pp5", { "--numerics=relaxed" }, 0u },
		{ "serve", "pp5_fitq2", { FITQ2_FOLDER }, 1u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_taper=0" },
		  0u },
		{ "serve", "pp4_fitq2", { FITQ2_FOLDER }, 0u },
		{ "serve", "tp4_fitq2", { FITQ2_FOLDER }, 0u },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(words_parse(cases[index].command,
					  cases[index].split,
					  cases[index].words) &&
					      prefill_taper_applied() ==
						      cases[index].taper ?
				      0 :
				      1);
		int status = 0;
		const bool good = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!good)
			(void)fprintf(stderr, "failed taper: %s %s case %zu\n",
				      cases[index].command, cases[index].split,
				      index);
		passed = good && passed;
	}
	return passed;
}

/* --prefill_shared_chunks: 1 for PP5's and PP5_FITQ2's serve with the reference CMP order, 0 on every other split, for
 * generate and with a word that needs one prompt a chunk; a given value wins, a given 1 with such a word or the relaxed
 * order is refused. with shared chunks PP5 takes 1 (0 for prefill), PP5_FITQ2 takes 2 for every focus.
 * A given --prefill_mixed_chunks wins, nonzero needs shared chunks. Each parse in a child. */
struct shared_chunks_case {
	const char *command, *split, *words[TEST_KNOB_WORDS];
	bool is_taken;
	uint32_t chunks, mixed;
};

static bool shared_chunks_parse(const struct shared_chunks_case *own)
{
	const bool is_taken = words_parse(own->command, own->split, own->words);
	return is_taken == own->is_taken &&
	       (!is_taken || (prefill_shared_chunks_applied() == own->chunks &&
			      prefill_mixed_chunks_applied() == own->mixed));
}

static bool shared_chunks_cases(void)
{
	static const struct shared_chunks_case cases[] = {
		{ "serve", "pp5", { NULL }, true, 1u, 1u },
		{ "serve", "pp5", { "--session_slots=1" }, true, 1u, 1u },
		{ "serve", "pp5", { "--focus=ttft" }, true, 1u, 1u },
		{ "serve", "pp5", { "--prefill_shared_chunks=0" }, true, 0u, 0u },
		{ "serve", "pp5", { "--numerics=relaxed" }, true, 0u, 0u },
		{ "serve", "pp5", { "--prefill_order=1" }, true, 0u, 0u },
		{ "serve", "pp5", { "--prefill_decode_rows=256" }, true, 0u, 0u },
		{ "serve",
		  "pp5",
		  { "--prefill_shared_chunks=1", "--prefill_order=1" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_shared_chunks=1", "--prefill_chunk_rows=256" },
		  false,
		  0u,
		  0u },
		/* the order given itself, or the numerics' own */
		{ "serve",
		  "pp5",
		  { "--prefill_shared_chunks=1", "--cmp_order=relaxed" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_shared_chunks=1", "--numerics=relaxed" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_shared_chunks=1", "--cmp_order=reference" },
		  true,
		  1u,
		  1u },
		{ "serve", "pp5", { "--prefill_mixed_chunks=0" }, true, 1u, 0u },
		{ "serve", "pp5", { "--focus=decode" }, true, 1u, 1u },
		{ "serve", "pp5", { "--focus=prefill" }, true, 1u, 0u },
		{ "serve",
		  "pp5",
		  { "--focus=prefill", "--prefill_mixed_chunks=1" },
		  true,
		  1u,
		  1u },
		{ "serve",
		  "pp5",
		  { "--focus=prefill", "--prefill_shared_chunks=0" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_mixed_chunks=1", "--prefill_shared_chunks=0" },
		  false,
		  0u,
		  0u },
		{ "serve", "pp5_fitq2", { FITQ2_FOLDER }, true, 1u, 2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_chat_turns=1",
		    "--prefill_ladder_halves=1", "--wide_rows=1024" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_chat_turns=1" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_chat_turns=2" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--focus=decode" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--focus=prefill" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--concurrency=single" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_mixed_chunks=1" },
		  true,
		  1u,
		  1u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_mixed_chunks=2" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_mixed_chunks=3" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_mixed_chunks=2",
		    "--prefill_shared_chunks=0" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_mixed_chunks=2" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--fitq2_original_from=40" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_mixed_chunks=0" },
		  true,
		  1u,
		  0u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_shared_chunks=0" },
		  true,
		  0u,
		  0u },
		/* its CMP cards take the relaxed order only with other numerics than exact, or where it is given */
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--numerics=relaxed" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_shared_chunks=1",
		    "--numerics=relaxed" },
		  false,
		  0u,
		  0u },
		/* the chat turns' chunks of half the rows need a program of so many */
		{ "serve",
		  "pp5",
		  { "--prefill_chat_turns=1", "--prefill_ladder_halves=1",
		    "--wide_rows=64" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_chat_turns=1", "--prefill_ladder_halves=1",
		    "--wide_rows=128" },
		  true,
		  1u,
		  1u },
		{ "serve",
		  "pp5",
		  { "--prefill_chat_turns=1", "--prefill_ladder_halves=1",
		    "--wide_rows=2048" },
		  true,
		  1u,
		  1u },
		{ "serve",
		  "pp5",
		  { "--prefill_chat_turns=1", "--prefill_ladder_halves=1",
		    "--wide_rows=2048", "--prefill_ladder_1024=0" },
		  false,
		  0u,
		  0u },
		{ "serve", "pp5", { "--prefill_taper=1" }, true, 1u, 1u },
		{ "serve", "pp5", { "--prefill_taper=0" }, true, 1u, 1u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_taper=1" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_taper=1" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_taper=1", "--prefill_shared_chunks=0" },
		  false,
		  0u,
		  0u },
		{ "serve", "pp5", { "--prefill_join_tail=1" }, false, 0u, 0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=1" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=2" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=2",
		    "--prefill_cone_skip=0" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=3" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=3", "--wide_rows=4096",
		    "--prefill_fast_math=32" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=3", "--wide_rows=4096" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=4", "--wide_rows=4096" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_join_tail=1", "--wide_rows=1024" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_taper=1" },
		  false,
		  0u,
		  0u },
		/* the ladder's halves need shared chunks */
		{ "serve", "pp5", { "--prefill_ladder_halves=1" }, true, 1u, 1u },
		{ "serve",
		  "pp5_fitq2",
		  { FITQ2_FOLDER, "--prefill_ladder_halves=1" },
		  true,
		  1u,
		  2u },
		{ "serve",
		  "pp5",
		  { "--prefill_ladder_halves=1", "--prefill_shared_chunks=0" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "pp5",
		  { "--prefill_ladder_halves=1", "--numerics=relaxed" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_exl3",
		  { "--prefill_ladder_halves=1" },
		  false,
		  0u,
		  0u },
		{ "serve", "pp5_a4nx", { NULL }, true, 0u, 0u },
		{ "serve", "tp4_pro", { NULL }, true, 0u, 0u },
		{ "serve", "tp4_exl3", { NULL }, true, 0u, 0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_shared_chunks=1", "--prefill_join_tail=2",
		    "--wide_rows=2048" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_shared_chunks=1", "--prefill_join_tail=3",
		    FRONT_WIDE },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_shared_chunks=1", FRONT_FAST },
		  true,
		  1u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=single",
		    "--prefill_shared_chunks=1", "--prefill_join_tail=2" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_shared_chunks=1" },
		  true,
		  1u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_shared_chunks=1", "--prefill_order=2",
		    "--prefill_decode_rows=256" },
		  true,
		  1u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=multiple",
		    "--prefill_shared_chunks=1", "--prefill_mixed_chunks=1" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--concurrency=single",
		    "--prefill_shared_chunks=1" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq2",
		  { FITQ2_FOLDER, "--prefill_shared_chunks=1" },
		  true,
		  0u,
		  0u },
		{ "serve",
		  "tp4_exl3",
		  { "--concurrency=multiple", "--prefill_shared_chunks=1" },
		  false,
		  0u,
		  0u },
		{ "serve", "tp4_fitq2", { FITQ2_FOLDER }, true, 0u, 0u },
		{ "serve", "tp4_fitq", { NULL }, true, 0u, 0u },
		{ "serve",
		  "tp4_fitq",
		  { "--prefill_shared_chunks=1" },
		  false,
		  0u,
		  0u },
		{ "serve",
		  "tp4_fitq",
		  { "--prefill_mixed_chunks=1" },
		  false,
		  0u,
		  0u }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(shared_chunks_parse(&cases[index]) ? 0 : 1);
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(stderr,
				      "failed shared chunks: %s %s %s\n",
				      cases[index].command, cases[index].split,
				      cases[index].words[0] != NULL ?
					      cases[index].words[0] :
					      "");
		passed = case_passed && passed;
	}
	return passed;
}

/* --fitq2_original_from without a value follows the folder on PP5_FITQ2 alone: 32, or every layer from the folder where
 * its matrices hold 3 bits a weight or more; a given value wins. PP4_FITQ2, which has no PRO, keeps no original layer
 * unless a value is given. Each parse in a child. */
static bool fitq2_original_from_cases(void)
{
	static const struct {
		const char *split, *words[TEST_KNOB_WORDS];
		uint32_t millibits, original_from;
		bool is_by_folder;
	} cases[] = { { "pp5_fitq2",
			{ FITQ2_FOLDER },
			DS41F_FITQ2_WIDE_MILLIBITS - 1u,
			DS41F_PP5_FITQ2_ORIGINAL_FROM,
			true },
		      { "pp5_fitq2",
			{ FITQ2_FOLDER },
			DS41F_FITQ2_WIDE_MILLIBITS,
			DS41F_LAYERS,
			true },
		      { "pp5_fitq2",
			{ FITQ2_FOLDER, "--fitq2_original_from=32" },
			DS41F_FITQ2_WIDE_MILLIBITS,
			DS41F_PP5_FITQ2_ORIGINAL_FROM,
			false },
		      { "pp4_fitq2",
			{ FITQ2_FOLDER },
			DS41F_FITQ2_WIDE_MILLIBITS - 1u,
			DS41F_LAYERS,
			false },
		      { "pp4_fitq2",
			{ FITQ2_FOLDER, "--fitq2_original_from=32" },
			DS41F_FITQ2_WIDE_MILLIBITS - 1u,
			DS41F_PP5_FITQ2_ORIGINAL_FROM,
			false },
		      { "tp4_fitq2",
			{ FITQ2_FOLDER },
			DS41F_FITQ2_WIDE_MILLIBITS - 1u,
			DS41F_LAYERS,
			false } };
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0) {
			bool is_by_folder = !cases[index].is_by_folder;
			_exit(words_parse("serve", cases[index].split,
					  cases[index].words) &&
					      model_options()->fitq2_original_from(
						      cases[index].millibits,
						      &is_by_folder) ==
						      cases[index]
							      .original_from &&
					      ds41f_fitq2_original_from ==
						      cases[index]
							      .original_from &&
					      is_by_folder ==
						      cases[index].is_by_folder ?
				      0 :
				      1);
		}
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(stderr,
				      "failed fitq2_original_from: case %zu\n",
				      index);
		passed = case_passed && passed;
	}
	return passed;
}

/* DIAG_STATE_DIGESTS in the environment: refused with the elastic session pool, whose sessions' ranges have no memory
 * behind most of them; taken with the static one, and the elastic pool without it. In a child. */
#define TEST_DIGESTS_CASES \
	4u /* the pool, elastic or not, by the variable, given or not */
static bool state_digests_case(bool is_elastic, bool is_given)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0) {
		char program[] = "anemone", serve[] = "serve",
		     placement[] = "--placement=tp4_fitq",
		     pool[] = "--session_pool=elastic", tables[] = "tables",
		     weights[] = "weights";
		char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve,
							    placement };
		int count = TEST_OPTION_START + 1;
		if (is_elastic)
			arguments[count++] = pool;
		arguments[count++] = tables;
		arguments[count++] = weights;
		struct axis_arguments_record expanded = { 0 };
		const int changed =
			is_given ? setenv(STATE_DIGESTS_ENVIRONMENT, "1", 1) :
				   unsetenv(STATE_DIGESTS_ENVIRONMENT);
		_exit(changed == 0 && axis_expand(count, arguments, &expanded) &&
				      parse_arguments(expanded.count,
						      expanded.values) ==
					      !(is_elastic && is_given) ?
			      0 :
			      1);
	}
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(stderr,
			      "failed state digests: elastic %d given %d\n",
			      is_elastic ? 1 : 0, is_given ? 1 : 0);
	return passed;
}

/* --image_prefix by split: 0 on the tensor splits but tp4_fitq, 1 elsewhere; a given value wins. Each parse in a
 * child. */
static bool image_prefix_parse(const char *split, const char *word, bool is_off)
{
	char program[] = "anemone", serve[] = "serve", tables[] = "tables",
	     weights[] = "weights", placement[TEST_PLACEMENT_BYTES],
	     given[TEST_PLACEMENT_BYTES];
	(void)snprintf(placement, sizeof(placement), "--placement=%s", split);
	(void)snprintf(given, sizeof(given), "%s", word);
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
	int count = TEST_OPTION_START;
	arguments[count++] = placement;
	if (given[0] != '\0')
		arguments[count++] = given;
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	return axis_expand(count, arguments, &expanded) &&
	       parse_arguments(expanded.count, expanded.values) &&
	       image_prefix_is_off() == is_off;
}

static bool image_prefix_cases(void)
{
	static const char *const words[] = { "", "--image_prefix=0",
					     "--image_prefix=1" };
	bool passed = true;
	for (size_t split = 0; split < TEST_SPLITS; split++)
		for (size_t word = 0; word < sizeof(words) / sizeof(words[0]);
		     word++) {
			const bool is_off =
				word == 0 ? strncmp(split_names[split], "tp4",
						    strlen("tp4")) == 0 &&
						    strcmp(split_names[split],
							   "tp4_fitq") != 0 :
					    word == 1;
			axis_cases_run++;
			const pid_t child = fork();
			if (child == 0)
				_exit(image_prefix_parse(split_names[split],
							 words[word], is_off) ?
					      0 :
					      1);
			int status = 0;
			const bool case_passed =
				child > 0 &&
				waitpid(child, &status, 0) == child &&
				WIFEXITED(status) && WEXITSTATUS(status) == 0;
			if (!case_passed)
				(void)fprintf(
					stderr,
					"failed image prefix: %s serve %s\n",
					split_names[split], words[word]);
			passed = case_passed && passed;
		}
	return passed;
}

/* --expert_scale_bits by split, concurrency and command: 4 from concurrency=multiple on a serve of PP5, else 8; a given
 * value wins. Each parse in a child. */
static const struct scale_bits_case {
	const char *command, *split, *concurrency, *given;
	uint32_t expected;
} scale_bits_table[] = {
	{ "serve", "pp5", "--concurrency=multiple", NULL,
	  DS41F_EXPERT_SCALE_NIBBLE_BITS },
	{ "serve", "pp5", "--concurrency=multiple", "--expert_scale_bits=8",
	  DS41F_EXPERT_SCALE_BYTE_BITS },
	{ "generate", "pp5", "--concurrency=multiple", NULL,
	  DS41F_EXPERT_SCALE_BYTE_BITS },
	{ "generate", "pp5", "--concurrency=multiple", "--expert_scale_bits=4",
	  DS41F_EXPERT_SCALE_NIBBLE_BITS },
	{ "serve", "pp5", "--concurrency=balanced", NULL,
	  DS41F_EXPERT_SCALE_BYTE_BITS },
	{ "serve", "pp5", "--concurrency=single", NULL,
	  DS41F_EXPERT_SCALE_BYTE_BITS },
	{ "serve", "pp5", "--concurrency=single", "--expert_scale_bits=4",
	  DS41F_EXPERT_SCALE_NIBBLE_BITS },
	{ "serve", "pp5_a4nx", "--concurrency=multiple", NULL,
	  DS41F_EXPERT_SCALE_BYTE_BITS },
	{ "serve", "tp4_fitq", "--concurrency=multiple", NULL,
	  DS41F_EXPERT_SCALE_BYTE_BITS },
};

static bool scale_bits_parse(const struct scale_bits_case *item)
{
	char program[] = "anemone", messages[] = "messages",
	     tables[] = "tables", weights[] = "weights",
	     command[TEST_PLACEMENT_BYTES], placement[TEST_PLACEMENT_BYTES],
	     concurrency[TEST_PLACEMENT_BYTES], given[TEST_PLACEMENT_BYTES];
	(void)snprintf(command, sizeof(command), "%s", item->command);
	(void)snprintf(placement, sizeof(placement), "--placement=%s",
		       item->split);
	(void)snprintf(concurrency, sizeof(concurrency), "%s",
		       item->concurrency);
	(void)snprintf(given, sizeof(given), "%s",
		       item->given == NULL ? "" : item->given);
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, command, placement,
						    concurrency };
	int count = TEST_OPTION_START + 1 + 1;
	if (item->given != NULL)
		arguments[count++] = given;
	if (strcmp(item->command, "generate") == 0)
		arguments[count++] = messages;
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	return axis_expand(count, arguments, &expanded) &&
	       parse_arguments(expanded.count, expanded.values) &&
	       ds41f_expert_scale_bits == item->expected;
}

static bool scale_bits_cases(void)
{
	bool all_passed = true;
	for (size_t index = 0;
	     index < sizeof(scale_bits_table) / sizeof(scale_bits_table[0]);
	     index++) {
		const struct scale_bits_case *const item =
			&scale_bits_table[index];
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(scale_bits_parse(item) ? 0 : 1);
		int status = 0;
		const bool passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!passed)
			(void)fprintf(stderr,
				      "failed scale bits: %s %s %s %s\n",
				      item->command, item->split,
				      item->concurrency,
				      item->given == NULL ? "" : item->given);
		all_passed = passed && all_passed;
	}
	return all_passed;
}

/* A default never turns a working serve into a refusal. PP5's depth default takes any device
 * draft (--draft=hybrid: five flights at max); a knob that serves one session (one_session_knob) given without
 * --session_slots takes one session; a given count above one, or max, is refused. Each parse in a child. */
#define TEST_ONE_SESSION_WORDS 40u
#define TEST_LONG_OPTION_BYTES \
	512u /* a word of the reference recipe (its --layout) */
enum one_session_expect {
	TEST_REFUSED,
	TEST_PARSED,
	TEST_ONE_SESSION,
	TEST_HYBRID_FLIGHTS,
	TEST_THIN_PREFIX, /* a kept short prefix may stay (engine_thin_prefix) */
	TEST_NO_THIN_PREFIX
};
struct one_session_test {
	const char *words[TEST_ONE_SESSION_WORDS];
	enum one_session_expect expect;
};

static bool one_session_case(const struct one_session_test *test);

static bool isolated_serve_case(const struct one_session_test *test)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(one_session_case(test) ? 0 : 1);
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fprintf(stderr, "failed serve case: %s %s\n",
			      test->words[0],
			      test->words[1] != NULL ? test->words[1] : "");
	return passed;
}

static bool one_session_case(const struct one_session_test *test)
{
	char program[] = "anemone", serve[] = "serve", tables[] = "tables",
	     weights[] = "weights";
	char words[TEST_ONE_SESSION_WORDS][TEST_LONG_OPTION_BYTES];
	char *arguments[TEST_ARGUMENT_CAPACITY] = { program, serve };
	int count = TEST_OPTION_START;
	for (size_t index = 0;
	     index < TEST_ONE_SESSION_WORDS && test->words[index] != NULL;
	     index++) {
		(void)snprintf(words[index], sizeof(words[index]), "%s",
			       test->words[index]);
		arguments[count++] = words[index];
	}
	arguments[count++] = tables;
	arguments[count++] = weights;
	struct axis_arguments_record expanded = { 0 };
	const bool parsed = axis_expand(count, arguments, &expanded) &&
			    parse_arguments(expanded.count, expanded.values);
	axis_arguments_free(&expanded);
	switch (test->expect) {
	case TEST_REFUSED:
		return !parsed;
	case TEST_PARSED:
		return parsed;
	case TEST_ONE_SESSION:
		return parsed && session_slots == 1u && !session_slots_max &&
		       (ds41f_official_reference != 0 ||
			prefill_prefix_stable != 0 ||
			prefix_cold_plan_is_qualified());
	case TEST_HYBRID_FLIGHTS:
		return parsed && speculative == SPECULATIVE_HYBRID &&
		       session_slots_max &&
		       pipeline_steps ==
			       DS41F_ORIGINAL_PP5_MULTI_PIPELINE_STEPS;
	case TEST_THIN_PREFIX:
		return parsed && prefix_thin_is_qualified();
	case TEST_NO_THIN_PREFIX:
		return parsed && !prefix_thin_is_qualified();
	}
	return false;
}

static bool one_session_cases(const struct axis_choice *reference)
{
	struct one_session_test tests[] = {
		{ { "--draft=hybrid" }, TEST_HYBRID_FLIGHTS },
		/* a thin row's bits hold beside any others only on a FITQ map, and an EXL3 map with the experts'
		 * rotation by layer, under the whole recipe */
		{ { "--placement=tp4_fitq" }, TEST_THIN_PREFIX },
		{ { "--placement=tp4_fitq", "--tp_ring_column_owners=0" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_fitq", "--batch_thin_bits=0" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_fitq", "--tp_wire_bf16=0" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_exl3" }, TEST_THIN_PREFIX },
		{ { "--placement=tp4_exl3", "--exl3_expert_rotation=0" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_exl3", "--batch_thin_bits=0" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_exl3", "--tp_decode_round_once=1" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_fitq", "--tp_decode_round_once=1" },
		  TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_a4nx" }, TEST_NO_THIN_PREFIX },
		{ { "--placement=pp5" }, TEST_NO_THIN_PREFIX },
		{ { "--placement=tp4_exl3", "--prefix_reuse_exact=1" },
		  TEST_ONE_SESSION },
		{ { "--placement=tp4_exl3", "--prefix_reuse_exact=1",
		    "--session_slots=4" },
		  TEST_REFUSED },
		{ { "--placement=tp4_exl3", "--prefix_reuse_exact=1",
		    "--session_slots=max" },
		  TEST_REFUSED },
		{ { "--placement=tp4_exl3", "--session_fork=1" },
		  TEST_ONE_SESSION },
		{ { "--placement=tp4_exl3", "--session_fork=1",
		    "--session_slots=2" },
		  TEST_REFUSED },
		/* the PP5 reference recipe's serve words, without its --session_slots=1 (below) */
		{ { TEST_AXES_OFF }, TEST_ONE_SESSION },
		{ { TEST_AXES_OFF, "--session_slots=2" }, TEST_REFUSED }
	};
	const size_t test_count = sizeof(tests) / sizeof(tests[0]);
	const size_t reference_first = test_count - TEST_OPTION_ORDERS;
	const size_t bytes = reference == NULL ?
				     0 :
				     strlen(reference->settings) +
					     strlen(reference->serve_settings) +
					     sizeof("\n");
	char *const storage = bytes != 0 ? malloc(bytes) : NULL;
	bool passed = storage != NULL;
	if (passed)
		(void)snprintf(storage, bytes, "%s\n%s", reference->settings,
			       reference->serve_settings);
	char *save = NULL;
	for (char *setting = storage == NULL ? NULL :
					       strtok_r(storage, "\n", &save);
	     setting != NULL; setting = strtok_r(NULL, "\n", &save)) {
		if (strncmp(setting, "--session_slots=",
			    strlen("--session_slots=")) == 0)
			continue;
		for (size_t index = reference_first; index < test_count;
		     index++) {
			size_t used = 0;
			while (used < TEST_ONE_SESSION_WORDS &&
			       tests[index].words[used] != NULL)
				used++;
			passed = used + 1u < TEST_ONE_SESSION_WORDS && passed;
			if (used + 1u < TEST_ONE_SESSION_WORDS)
				tests[index].words[used] = setting;
		}
	}
	for (size_t index = 0; index < test_count && passed; index++)
		passed = isolated_serve_case(&tests[index]) && passed;
	free(storage);
	return passed;
}

/* A context off the model's granule is refused at parse, by name, on both commands; a
 * multiple of it parses. */
static bool context_granule_cases(void)
{
	static const struct one_session_test serves[] = {
		{ { "--context_tokens=131000" }, TEST_REFUSED },
		{ { "--context_tokens=131072" }, TEST_PARSED }
	};
	const char *const off_granule[] = { "--context_tokens=131000" };
	const char *const on_granule[] = { "--context_tokens=131072" };
	bool passed = isolated_raw_case(off_granule, 1u, true, false, true);
	passed = isolated_raw_case(on_granule, 1u, true, true, true) && passed;
	for (size_t index = 0; index < sizeof(serves) / sizeof(serves[0]);
	     index++)
		passed = isolated_serve_case(&serves[index]) && passed;
	return passed;
}

/* A TP4_EXL3 BATCH serve's fit bisects 1 to its eight sessions (2 Dec; it tried only eight before), and its refusal
 * gives the most that fit at the context, with the --session_slots=max advice, and the longest context of its count:
 * TP4_EXL3's measured BATCH serve (multiple, 64K, eight slots) on cards that hold everything fits eight; on cards of a
 * MiB it fits none, for memory. */
#define TEST_REFUSAL_BYTES 1024u
/* sessions_refused's line (stderr) into text (bytes long): whether it was captured. */
static bool refusal_captured(const struct slot_fit *fit,
			     const struct program_limits *limits,
			     const uint64_t *budget_bytes_of_card,
			     bool best_named, char *text, size_t bytes)
{
	FILE *const capture = tmpfile();
	(void)fflush(stderr);
	const int saved = dup(STDERR_FILENO);
	bool passed = capture != NULL && saved >= 0 &&
		      dup2(fileno(capture), STDERR_FILENO) == STDERR_FILENO;
	if (passed)
		(void)sessions_refused(fit, limits, budget_bytes_of_card,
				       best_named);
	(void)fflush(stderr);
	passed = saved >= 0 && dup2(saved, STDERR_FILENO) == STDERR_FILENO &&
		 passed;
	text[0] = '\0';
	if (capture != NULL) {
		passed = fseek(capture, 0L, SEEK_SET) == 0 && passed;
		clearerr(capture);
		const size_t got = fread(text, 1u, bytes - 1u, capture);
		text[got] = '\0';
		(void)fclose(capture);
	}
	if (saved >= 0)
		(void)close(saved);
	return passed;
}

/* A BATCH serve's fit on a split, whose cards hold any count or none: the split's most sessions, which is its BATCH
 * set's (serve_slots_most), and the refusal's text. */
struct batch_fit_split {
	const char *placement;
	uint32_t most;
};

static bool batch_fit_case(const struct batch_fit_split *fitted)
{
	char program[] = "anemone", serve[] = "serve",
	     placement[TEST_PLACEMENT_BYTES],
	     multiple[] = "--concurrency=multiple", slots[] = TEST_BATCH_SLOTS,
	     context[] = "--context_tokens=65536", tables[] = "tables",
	     weights[] = "weights";
	char *arguments[] = { program, serve,	placement, multiple,
			      slots,   context, tables,	   weights };
	const struct tensor_fit_split split = { fitted->placement,
						DS41F_TEST_MODEL_V41_CHANGE_EXL3,
						DS41F_TP4_RANKS,
						false,
						{ NULL } };
	struct axis_arguments_record expanded = { 0 };
	(void)snprintf(placement, sizeof(placement), "%s", fitted->placement);
	bool passed =
		axis_expand((int)(sizeof(arguments) / sizeof(arguments[0])),
			    arguments, &expanded) &&
		parse_arguments(expanded.count, expanded.values) &&
		expanded.choice->serve_slots_most == fitted->most &&
		batch_rows[0] != 0u && batch_serving() &&
		session_slots == TEST_BATCH_SESSIONS;
	card_count = split.cards;
	const struct ds41f_test_model_v41_change change = {
		.kind = split.pack_kind
	};
	passed = passed &&
		 ds41f_test_model_v41_draft_pack_open(change, &pack) ==
			 STATUS_OK;
	uint32_t *const card_of_unit =
		passed ? calloc(pack_header_of(pack)->unit_count,
				sizeof(*card_of_unit)) :
			 NULL;
	const struct slot_fit fit = { NULL,
				      (uint64_t)card_memory_kept_free_mib *
					      BYTES_PER_MIB,
				      card_of_unit, false };
	uint64_t roomy[BACKEND_MAXIMUM_CARDS], tiny[BACKEND_MAXIMUM_CARDS];
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++) {
		roomy[card] = TEST_TP_FIT_ROOMY_BYTES;
		tiny[card] = BYTES_PER_MIB;
	}
	const struct program_limits limits = options_limits();
	result_status refusal = STATUS_INVALID_ARGUMENT;
	passed = passed && card_of_unit != NULL;
	if (passed)
		tensor_fit_room(&split, roomy);
	const uint32_t roomy_most =
		passed ? slots_most(&fit, &limits, &refusal) : 0u;
	passed = passed && roomy_most == fitted->most && refusal == STATUS_OK;
	if (passed)
		tensor_fit_room(&split, tiny);
	passed = passed && slots_most(&fit, &limits, &refusal) == 0u &&
		 refusal == STATUS_OK;
	char text[TEST_REFUSAL_BYTES] = { 0 },
	     named[TEST_REFUSAL_BYTES] = { 0 };
	passed = passed && refusal_captured(&fit, &limits, tiny, false, text,
					    sizeof(text));
	/* after a line naming the better of thin steps and BATCH (cli_run.c batch_auto_explicit): thin steps' most as
	 * theirs alone, with no word that a count takes them */
	passed = passed && refusal_captured(&fit, &limits, tiny, true, named,
					    sizeof(named));
	passed = passed &&
		 strstr(text,
			"session slots: 8 sessions of 65536 tokens do not "
			"fit the cards; at this context 0 fit;") != NULL &&
		 strstr(named,
			"session slots: 8 sessions of 65536 tokens do not "
			"fit the cards; at this context 0 fit with thin "
			"steps;") != NULL &&
		 strstr(named, "--session_slots=") == NULL;
	/* cards that hold some: the count they hold is named, not max, which may take fewer */
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		tiny[card] =
			(uint64_t)TEST_PRODUCTION_CMP_FREE_MIB * BYTES_PER_MIB;
	if (passed)
		tensor_fit_room(&split, tiny);
	const uint32_t held = passed ? slots_most(&fit, &limits, &refusal) : 0u;
	char counted[TEST_OPTION_BYTES];
	(void)snprintf(counted, sizeof(counted),
		       "%" PRIu32 " fit (--session_slots=%" PRIu32 " takes",
		       held, held);
	passed = passed && held != 0u &&
		 refusal_captured(&fit, &limits, tiny, false, text,
				  sizeof(text)) &&
		 strstr(text, counted) != NULL;
	if (!passed)
		(void)fprintf(stderr,
			      "BATCH fit: %s, most %" PRIu32 " (%s); %s; %s",
			      fitted->placement, roomy_most,
			      status_text(refusal), text, named);
	free(card_of_unit);
	if (pack != NULL)
		pack_close(pack);
	pack = NULL;
	axis_arguments_free(&expanded);
	return passed;
}

static bool batch_fit_cases(void)
{
	static const struct batch_fit_split splits[] = {
		{ "--placement=tp4_exl3", STEP_BATCH_MOST_SLOTS },
		{ "--placement=tp4_fitq", STEP_BATCH_MOST_SLOTS },
		/* measured with one step's sessions open, no more */
		{ "--placement=tp4_a4nx", STEP_BATCH_MAXIMUM_SESSIONS },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(splits) / sizeof(splits[0]);
	     index++) {
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(batch_fit_case(&splits[index]) ? 0 : 1);
		int status = 0;
		const bool held = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!held)
			(void)fprintf(stderr, "failed BATCH fit: %s serve\n",
				      splits[index].placement);
		passed = held && passed;
	}
	return passed;
}

/* The fit line (sessions_fit_report) as a serve prints it on stdout, against expected. */
#define TEST_FIT_LINE_BYTES 512u
static bool fit_line_matches(uint32_t most, uint32_t served,
			     const struct program_limits *limits,
			     const struct axis_arguments_record *arguments,
			     const char *expected)
{
	FILE *const capture = tmpfile();
	(void)fflush(stdout);
	const int saved = dup(STDOUT_FILENO);
	bool passed = capture != NULL && saved >= 0 &&
		      dup2(fileno(capture), STDOUT_FILENO) == STDOUT_FILENO;
	if (passed)
		sessions_fit_report(most, served, limits, arguments);
	(void)fflush(stdout);
	passed = saved >= 0 && dup2(saved, STDOUT_FILENO) == STDOUT_FILENO &&
		 passed;
	char text[TEST_FIT_LINE_BYTES] = { 0 };
	if (capture != NULL) {
		passed = fseek(capture, 0L, SEEK_SET) == 0 && passed;
		clearerr(capture);
		const size_t bytes =
			fread(text, 1u, sizeof(text) - 1u, capture);
		text[bytes] = '\0';
		(void)fclose(capture);
	}
	if (saved >= 0)
		(void)close(saved);
	/* the line ends with each card's free MiB as the fit read it */
	char wanted[TEST_FIT_LINE_BYTES] = { 0 };
	int written = snprintf(wanted, sizeof(wanted),
			       "%.*s; card free MiB at the fit",
			       (int)(strlen(expected) - 1u), expected);
	for (uint32_t card = 0; written > 0 && card < card_count; card++)
		written += snprintf(
			wanted + written, sizeof(wanted) - (size_t)written,
			" %" PRIu32 ": %" PRIu64, card,
			(uint64_t)(descriptions[card].memory_free_bytes /
				   BYTES_PER_MIB));
	passed = passed && written > 0 && (size_t)written + 1u < sizeof(wanted);
	if (passed)
		wanted[written] = '\n';
	if (passed && strcmp(text, wanted) != 0)
		(void)fprintf(stderr, "fit line: %s", text);
	return passed && strcmp(text, wanted) == 0;
}

/* axis_expand of "anemone serve PLACEMENT [EXTRA] tables weights" (this forked child's environment) with the rerun
 * word (NULL: none; a closing "PID" stands for this process's PID): whether it expanded, the word read and cleared. */
static bool rerun_expand(const char *placement_word, const char *word,
			 const char *extra,
			 struct axis_arguments_record *expanded)
{
	/* static: the expansion's values point into these words, which its callers read after the return
	 * (expanded_value); the next call rewrites them */
	static char program[] = "anemone", serve[] = "serve",
		    placement[TEST_OPTION_BYTES], tables[] = "tables",
		    weights[] = "weights", given[TEST_OPTION_BYTES],
		    made[TEST_OPTION_BYTES];
	(void)snprintf(placement, sizeof(placement), "%s", placement_word);
	(void)snprintf(given, sizeof(given), "%s", extra != NULL ? extra : "");
	if (word != NULL) {
		const size_t stem =
			strlen(word) >= strlen(TEST_PID_WORD) &&
					strcmp(word + strlen(word) -
						       strlen(TEST_PID_WORD),
					       TEST_PID_WORD) == 0 ?
				strlen(word) - strlen(TEST_PID_WORD) :
				strlen(word);
		(void)snprintf(made, sizeof(made), "%.*s", (int)stem, word);
		if (stem != strlen(word))
			(void)snprintf(made + stem, sizeof(made) - stem, "%ld",
				       (long)getpid());
	}
	static char *arguments[] = { program, serve,  placement,
				     given,   tables, weights };
	static char *plain[] = { program, serve, placement, tables, weights };
	if (word != NULL ? setenv(AXIS_BATCH_AUTO_ENVIRONMENT, made, 1) != 0 :
			   unsetenv(AXIS_BATCH_AUTO_ENVIRONMENT) != 0)
		return false;
	const bool expanded_ok =
		extra != NULL ?
			axis_expand(
				(int)(sizeof(arguments) / sizeof(arguments[0])),
				arguments, expanded) :
			axis_expand((int)(sizeof(plain) / sizeof(plain[0])),
				    plain, expanded);
	const bool cleared = getenv(AXIS_BATCH_AUTO_ENVIRONMENT) == NULL;
	(void)unsetenv(AXIS_BATCH_AUTO_ENVIRONMENT);
	return expanded_ok && cleared;
}

/* A concurrency=balanced TP4_EXL3 serve: its first run inserts the thin row and names the multiple row's BATCH set for
 * cli_run.c's rerun (batch_auto), unless the user's words give one slot, more than BATCH's 8, a pipeline depth BATCH
 * refuses or BATCH knobs; the rerun word "batch:N:PID" inserts the BATCH set with N to hold (batch_floor), "thin:PID"
 * the thin row with no further rerun. The word is read once and cleared; one that is not this process's (no PID,
 * another's), out of range, or on a command it does not apply to is refused (expanded false). */
static bool batch_auto_case(const char *word, const char *extra, bool expands,
			    const struct axis_choice *choice,
			    const struct axis_choice *auto_row, unsigned floor)
{
	struct axis_arguments_record expanded = { 0 };
	const bool expanded_ok =
		rerun_expand("--placement=tp4_exl3", word, extra, &expanded);
	const bool passed =
		expanded_ok == expands &&
		(!expands ||
		 (expanded.choice == choice &&
		  expanded.batch_auto == auto_row &&
		  expanded.batch_floor == floor &&
		  expanded.batch_over_rung ==
			  (word != NULL &&
			   strchr(word, AXIS_BATCH_AUTO_OVER_RUNG) != NULL) &&
		  !expanded.batch_fallback && expanded.slots_unmet == NULL));
	axis_arguments_free(&expanded);
	if (!passed)
		(void)fprintf(stderr, "failed BATCH auto: %s %s\n",
			      word != NULL ? word : "(first run)",
			      extra != NULL ? extra : "");
	return passed;
}

/* The expansion's value of a knob (its last word), else NULL. */
static const char *expanded_value(const struct axis_arguments_record *expanded,
				  const char *key)
{
	const char *value = NULL;
	for (int index = 0; index < expanded->count; index++)
		if (strncmp(expanded->values[index], key, strlen(key)) == 0)
			value = expanded->values[index] + strlen(key);
	return value;
}

/* Whether the BATCH programs parsed are menu's, each with its cost, or without any where the serve has none */
static bool menu_parsed(const struct ds41f_batch_menu *menu, bool priced)
{
	bool right = true;
	for (uint32_t place = 0; place < PROGRAM_BATCH_COSTS; place++)
		right = right && batch_rows[place] == menu->rows[place] &&
			batch_verifiers[place] == menu->verifiers[place] &&
			batch_step_us[place] ==
				(priced ? menu->step_us[place] : 0u);
	return right;
}

/* A category's BATCH programs and costs are the split's own menu's, for concurrency=multiple and for both reruns of a
 * concurrency=balanced serve; code has the programs with its fixed draft policy and no cost. generate's one program
 * has the menu's first cost where the category names one. Each parse in a child. */
static bool batch_category_cases(void)
{
	static const struct {
		const char *split, *folder;
		enum ds41f_batch_menu_index menu;
	} splits[] = {
		{ "tp4_exl3", NULL, DS41F_MENU_MAPS },
		{ "tp4_a4nx", NULL, DS41F_MENU_MAPS },
		{ "tp4_fitq", NULL, DS41F_MENU_MAPS },
		{ "tp4_fitq2", FITQ2_FOLDER, DS41F_MENU_FITQ2 },
	};
	static const struct {
		const char *command, *rerun; /* NULL: concurrency=multiple */
	} starts[] = { { "serve", NULL },
		       { "serve", "batch" },
		       { "serve", "batchwide" },
		       { "generate", NULL } };
	static const struct {
		const char *word;
		bool priced, names_costs;
	} categories[] = { { "--category=balanced", true, false },
			   { "--category=prose", true, true },
			   { "--category=structured", true, true },
			   { "--category=code", false, false } };
	const size_t split_count = sizeof(splits) / sizeof(splits[0]),
		     start_count = sizeof(starts) / sizeof(starts[0]),
		     category_count =
			     sizeof(categories) / sizeof(categories[0]);
	bool passed = true;
	for (size_t index = 0;
	     index < split_count * start_count * category_count; index++) {
		const size_t split = index / (start_count * category_count),
			     start = index / category_count % start_count,
			     category = index % category_count;
		const struct ds41f_batch_menu *const menu =
			&ds41f_batch_menus[splits[split].menu];
		const char *const rerun = starts[start].rerun;
		const bool serves = strcmp(starts[start].command, "serve") == 0;
		axis_cases_run++;
		const pid_t child = fork();
		if (child == 0) {
			const char *words[TEST_KNOB_WORDS] = {
				categories[category].word
			};
			size_t count = 1u;
			char word[TEST_OPTION_BYTES];
			(void)snprintf(word, sizeof(word), "%s:%u:%ld",
				       rerun != NULL ? rerun : "",
				       TEST_BATCH_SESSIONS, (long)getpid());
			if (rerun == NULL)
				words[count++] = "--concurrency=multiple";
			else if (setenv(AXIS_BATCH_AUTO_ENVIRONMENT, word, 1) !=
				 0)
				_exit(1);
			if (splits[split].folder != NULL)
				words[count] = splits[split].folder;
			_exit(words_parse(starts[start].command,
					  splits[split].split, words) &&
					      (serves ?
						       menu_parsed(
							       menu,
							       categories[category]
								       .priced) :
						       batch_step_us[0] ==
							       (categories[category]
										.names_costs ?
									menu->step_us
										[0] :
									0u)) &&
					      (categories[category].priced ||
					       draft_policy.depth_policy ==
						       DRAFT_DEPTH_FIXED) ?
				      0 :
				      1);
		}
		int status = 0;
		const bool case_passed =
			child > 0 && waitpid(child, &status, 0) == child &&
			WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!case_passed)
			(void)fprintf(
				stderr,
				"failed BATCH menu of a category: %s %s, %s %s\n",
				starts[start].command, splits[split].split,
				rerun != NULL ? rerun : "multiple",
				categories[category].word);
		passed = case_passed && passed;
	}
	return passed;
}

/* TP4_FITQ's and TP4_A4NX's BATCH sets have a fallback knob (axes.json fallback_settings: --tp_draft_layers=0 since
 * 7 Dec), their fits' retry where the set alone holds fewer than the floor (5 Dec, FITQ: 7 sessions at 65536; 7 Dec,
 * A4NX's a4nx30 map: 2): a concurrency=balanced first run
 * names it open (batch_fallback: its fallback oracles run) unless the user's words give its key; the rerun words
 * "batchfallback:N:PID" and "batchfallbackwide:N:PID" insert the BATCH set with it as a given word (the set's
 * --tp_draft_shards=1 kept, no layers raised; the wide one at 2048 rows); where it is not open, or on TP4_EXL3, which
 * has none, those words are refused. */
static bool batch_fallback_cases(void)
{
	static const struct {
		const char *placement, *word, *extra;
		bool expands, fallback, wide;
	} cases[] = {
		{ "--placement=tp4_fitq", NULL, NULL, true, true, false },
		{ "--placement=tp4_fitq", NULL, "--tp_draft_layers=0", true,
		  false, false },
		{ "--placement=tp4_fitq", NULL, "--focus=decode", true, false,
		  false },
		{ "--placement=tp4_exl3", NULL, NULL, true, false, false },
		{ "--placement=tp4_a4nx", NULL, NULL, true, true, false },
		{ "--placement=tp4_a4nx", NULL, "--focus=decode", true, false,
		  false },
		{ "--placement=tp4_fitq", "batchfallback:8:PID", NULL, true,
		  true, false },
		{ "--placement=tp4_a4nx", "batchfallback:8:PID", NULL, true,
		  true, false },
		/* an explicit count thin steps do not hold, rerun for it (cli_run.c batch_auto_explicit) */
		{ "--placement=tp4_a4nx", "batchfallback:8:PID",
		  "--session_slots=8", true, true, false },
		{ "--placement=tp4_fitq", "batchfallbackwide:8:PID", NULL, true,
		  true, true },
		{ "--placement=tp4_fitq", "batch:8:PID", NULL, true, false,
		  false },
		{ "--placement=tp4_fitq", "batchfallback:8:PID",
		  "--tp_draft_layers=1", false, false, false },
		{ "--placement=tp4_fitq", "batchfallback:8:PID",
		  "--focus=decode", false, false, false },
		{ "--placement=tp4_exl3", "batchfallback:8:PID", NULL, false,
		  false, false },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct axis_arguments_record expanded = { 0 };
		const bool expanded_ok =
			rerun_expand(cases[index].placement, cases[index].word,
				     cases[index].extra, &expanded);
		const bool rerun = cases[index].word != NULL;
		const char *const shards =
			expanded_value(&expanded, "--tp_draft_shards=");
		const char *const layers =
			expanded_value(&expanded, "--tp_draft_layers=");
		const char *const wide =
			expanded_value(&expanded, "--wide_rows=");
		const bool case_passed =
			expanded_ok == cases[index].expands &&
			(!cases[index].expands ||
			 (expanded.batch_fallback == cases[index].fallback &&
			  (rerun ? expanded.batch_floor == TEST_BATCH_SESSIONS &&
					   expanded.batch_auto == NULL :
				   expanded.batch_auto != NULL) &&
			  (!rerun || !cases[index].fallback ||
			   (shards != NULL && strcmp(shards, "1") == 0 &&
			    layers != NULL && strcmp(layers, "0") == 0)) &&
			  (!rerun ||
			   (wide != NULL &&
			    strcmp(wide, cases[index].wide ? "2048" : "1024") ==
				    0))));
		axis_arguments_free(&expanded);
		if (!case_passed)
			(void)fprintf(stderr,
				      "failed BATCH fallback: %s %s %s\n",
				      cases[index].placement,
				      rerun ? cases[index].word : "(first run)",
				      cases[index].extra != NULL ?
					      cases[index].extra :
					      "");
		passed = case_passed && passed;
	}
	return passed;
}

/* TP4_FITQ's thin ladders open with the rotation by layer's rungs (ORDER_RUNGS), another TP sum order
 * (ds41f_splits.c): the exact recipe skips them (cli_fit.c fit_rung_exact_skipped) and no other rung of the split's
 * ladders changes the order. A command whose words give the rotation (that rung's rerun) keeps thin steps: no
 * concurrency=balanced BATCH
 * rerun is named, and a BATCH rerun word with it is refused; rotation 0 keeps the rerun, and so does TP4_EXL3, whose
 * ladders hold no such rung. */
#define ORDER_RUNGS 2u
static bool order_rung_cases(void)
{
	const struct model_split_support *const split =
		&ds41f_splits[GPU_SPLIT_TP4_FITQ];
	const char *const *const ladders[] = { split->fit_rungs,
					       split->prefill_fit_rungs,
					       split->batch_fit_rungs };
	const size_t order_rungs[] = { ORDER_RUNGS, ORDER_RUNGS, 0 };
	const enum numerics_code kept = numerics;
	bool passed = true;
	for (size_t ladder = 0; ladder < sizeof(ladders) / sizeof(ladders[0]);
	     ladder++) {
		passed = passed && ladders[ladder] != NULL;
		for (size_t rung = 0; passed && ladders[ladder][rung] != NULL;
		     rung++) {
			const char *const words = ladders[ladder][rung];
			const bool changing = rung < order_rungs[ladder];
			passed = fit_rung_order_changing(split, words) ==
				 changing;
			numerics = NUMERICS_EXACT;
			passed = passed &&
				 fit_rung_exact_skipped(split, words) ==
					 changing;
			numerics = NUMERICS_RELAXED;
			passed = passed &&
				 !fit_rung_exact_skipped(split, words);
		}
	}
	numerics = kept;
	static const struct {
		const char *placement, *word, *extra;
		bool expands, batch_auto;
	} cases[] = {
		{ "--placement=tp4_fitq", NULL, "--exl3_expert_rotation=1",
		  true, false },
		{ "--placement=tp4_fitq", NULL, "--exl3_expert_rotation=0",
		  true, true },
		{ "--placement=tp4_exl3", NULL, "--exl3_expert_rotation=1",
		  true, true },
		{ "--placement=tp4_fitq", "batch:8:PID",
		  "--exl3_expert_rotation=1", false, false },
	};
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct axis_arguments_record expanded = { 0 };
		const bool expanded_ok =
			rerun_expand(cases[index].placement, cases[index].word,
				     cases[index].extra, &expanded);
		const bool case_passed = expanded_ok == cases[index].expands &&
					 (!cases[index].expands ||
					  (expanded.batch_auto != NULL) ==
						  cases[index].batch_auto);
		axis_arguments_free(&expanded);
		if (!case_passed)
			(void)fprintf(stderr, "failed order rung: %s %s %s\n",
				      cases[index].placement,
				      cases[index].word != NULL ?
					      cases[index].word :
					      "(first run)",
				      cases[index].extra);
		passed = case_passed && passed;
	}
	if (!passed)
		(void)fputs("failed order rung cases\n", stderr);
	return passed;
}

/* The BATCH fit oracles' order (cli_fit.c batch_oracle_taken, batch_oracle_best): the oracle a rerun takes for a count
 * (a thin fit's floor, or an explicit count thin steps do not hold) and the best count a refusal names. Answers in
 * enum oracle_kind's order (wide rows, the set's, the fallback knobs at wide rows, at the set's), -1: none. */
struct batch_oracle_case {
	const char *name;
	int64_t held[ORACLES];
	uint32_t sessions, thin_most, taken, best_kind;
	int64_t best;
};

static bool batch_oracle_cases(void)
{
	static const struct batch_oracle_case cases[] = {
		/* a4nx30 at 8 x 65,536 (leases 4-5): thin steps 5, the set 2 (0 at wide rows), --tp_draft_layers=0 8 */
		{ "a4nx30 explicit 8",
		  { 0, 2, 4, 8 },
		  8u,
		  5u,
		  ORACLE_FALLBACK,
		  ORACLE_FALLBACK,
		  8 },
		{ "a4nx30 thin floor 5",
		  { 0, 2, 4, 8 },
		  5u,
		  5u,
		  ORACLE_FALLBACK,
		  ORACLE_FALLBACK,
		  8 },
		/* 2.2 bpw at 8 x 65,536 (v0.0.10-beta's start, lease 6): thin steps hold 42, the set 8 at both rows */
		{ "a4nx22 floor 8",
		  { 8, 8, -1, -1 },
		  8u,
		  8u,
		  ORACLE_WIDE,
		  ORACLES,
		  8 },
		/* the set before its fallback knobs; among equal bests the earlier route */
		{ "set holds",
		  { 4, 8, 8, 8 },
		  8u,
		  3u,
		  ORACLE_SET,
		  ORACLE_SET,
		  8 },
		/* none holds the count: the best is the fallback's 6, or thin steps' own 5 */
		{ "impossible",
		  { 0, 2, 4, 6 },
		  8u,
		  5u,
		  ORACLES,
		  ORACLE_FALLBACK,
		  6 },
		{ "impossible, thin best",
		  { 0, 2, -1, -1 },
		  8u,
		  5u,
		  ORACLES,
		  ORACLES,
		  5 },
		/* no answer from the set's oracle: its rows (the rerun's own fit decides), past a short wide answer */
		{ "no answers",
		  { -1, -1, -1, -1 },
		  8u,
		  5u,
		  ORACLE_SET,
		  ORACLES,
		  5 },
		{ "set unanswered",
		  { 4, -1, 8, 8 },
		  8u,
		  5u,
		  ORACLE_SET,
		  ORACLE_FALLBACK_WIDE,
		  8 },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		uint32_t best_kind = ORACLES + 1u;
		const int64_t best = batch_oracle_best(
			cases[index].held, cases[index].thin_most, &best_kind);
		const bool case_passed =
			batch_oracle_taken(cases[index].held,
					   cases[index].sessions) ==
				cases[index].taken &&
			best == cases[index].best &&
			best_kind == cases[index].best_kind;
		if (!case_passed)
			(void)fprintf(stderr, "failed BATCH oracle order: %s\n",
				      cases[index].name);
		passed = case_passed && passed;
	}
	return passed;
}

/* A rerun's word at the wide rows with a way back (cli_axes.h AXIS_BATCH_AUTO_BACK): the sessions it must hold and
 * those the set's own rows must where it does not; none on another word, and none above the first or below two */
struct back_case {
	const char *word;
	bool expands, over_rung;
	unsigned floor, back;
};

static bool batch_back_cases(void)
{
	static const struct back_case cases[] = {
		{ "batchwide:8-3:PID", true, false, 8u, 3u },
		{ "batchwide:8-3+:PID", true, true, 8u, 3u },
		{ "batchwide:4-4:PID", true, false, 4u, 4u },
		{ "batchfallbackwide:5-2:PID", true, false, 5u, 2u },
		{ "batchwide:8:PID", true, false, 8u, 0u },
		{ "batch:8-3:PID", false, false, 0u, 0u },
		{ "batchfallback:8-3:PID", false, false, 0u, 0u },
		{ "batchwide:3-8:PID", false, false, 0u, 0u },
		{ "batchwide:8-1:PID", false, false, 0u, 0u },
		{ "batchwide:8-:PID", false, false, 0u, 0u },
		{ "batchwide:8+-3:PID", false, false, 0u, 0u },
		{ "batchwide:8--3:PID", false, false, 0u, 0u },
		{ "batchwide:8-3", false, false, 0u, 0u },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct axis_arguments_record expanded = { 0 };
		const bool expands = rerun_expand("--placement=tp4_fitq",
						  cases[index].word, NULL,
						  &expanded);
		const char *const rows =
			expands ? expanded_value(&expanded, "--wide_rows=") :
				  NULL;
		const bool held =
			expands == cases[index].expands &&
			(!expands ||
			 (expanded.batch_floor == cases[index].floor &&
			  expanded.batch_back == cases[index].back &&
			  expanded.batch_over_rung == cases[index].over_rung &&
			  expanded.batch_wide && rows != NULL &&
			  strcmp(rows, "2048") == 0));
		if (!held)
			(void)fprintf(stderr, "failed BATCH way back: %s\n",
				      cases[index].word);
		axis_arguments_free(&expanded);
		passed = held && passed;
	}
	return passed;
}

/* The BATCH rerun's axes line names the sessions it holds (cli_axes.c axis_log): after a first run at max, the least
 * taken over its thin steps, or with AXIS_BATCH_AUTO_OVER_RUNG over its fit ladder's rung (cli_run.c batch_over_rung);
 * after an explicit --session_slots thin steps do not hold (cli_run.c batch_auto_explicit), the count it asks for.
 * Each expected line whole, with its end. */
struct rerun_line_case {
	const char *placement, *word, *extra, *expected;
};

static bool rerun_line_cases(void)
{
	static const struct rerun_line_case cases[] = {
		{ "--placement=tp4_a4nx", "batchfallback:8:PID",
		  "--session_slots=8",
		  "axes concurrency=balanced: the multiple row's BATCH set, rerun for the 8 sessions --session_slots "
		  "asks for, with its fallback knobs as given ones (the set alone holds fewer)\n" },
		{ "--placement=tp4_a4nx", "batchfallback:5:PID", NULL,
		  "axes concurrency=balanced: the multiple row's BATCH set, rerun for at least 5 sessions, with "
		  "its fallback knobs as given ones (the set alone holds fewer)\n" },
		{ "--placement=tp4_exl3", "batch:8:PID", "--session_slots=8",
		  "axes concurrency=balanced: the multiple row's BATCH set, rerun for the 8 sessions --session_slots "
		  "asks for\n" },
		{ "--placement=tp4_exl3", "batch:4:PID", NULL,
		  "axes concurrency=balanced: the multiple row's BATCH set, rerun for at least 4 sessions\n" },
		{ "--placement=tp4_fitq", "batchfallback:3+:PID", NULL,
		  "axes concurrency=balanced: the multiple row's BATCH set, rerun for at least 3 sessions, "
		  "the least taken over the first run's fit ladder rung, with its fallback knobs as given ones "
		  "(the set alone holds fewer)\n" },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		struct axis_arguments_record expanded = { 0 };
		char *log_text = NULL;
		size_t log_bytes = 0;
		bool case_passed = rerun_expand(cases[index].placement,
						cases[index].word,
						cases[index].extra, &expanded);
		FILE *const log =
			case_passed ? open_memstream(&log_text, &log_bytes) :
				      NULL;
		if (log != NULL) {
			axis_log(&expanded, log);
			case_passed = fclose(log) == 0 && case_passed;
		}
		case_passed = case_passed && log_text != NULL &&
			      strstr(log_text, cases[index].expected) != NULL;
		if (!case_passed)
			(void)fprintf(stderr, "failed rerun line: %s %s: %s",
				      cases[index].word,
				      cases[index].extra != NULL ?
					      cases[index].extra :
					      "",
				      log_text != NULL ? log_text :
							 "(no log)\n");
		free(log_text);
		axis_arguments_free(&expanded);
		passed = case_passed && passed;
	}
	return passed;
}

static bool batch_auto_cases(const struct axis_choice *thin,
			     const struct axis_choice *batch)
{
	static const struct {
		const char *word, *extra;
		bool expands, batch_row, auto_named;
		unsigned floor;
	} cases[] = {
		{ NULL, NULL, true, false, true, 0u },
		{ NULL, "--session_slots=4", true, false, true, 0u },
		{ NULL, "--session_slots=1", true, false, false, 0u },
		{ NULL, "--session_slots=12", true, false, true, 0u },
		{ NULL, TEST_ABOVE_BATCH_SLOTS, true, false, false, 0u },
		{ NULL, "--pipeline_steps=2", true, false, false, 0u },
		{ NULL, "--batch_rows=8", true, false, false, 0u },
		{ "batch:4:PID", NULL, true, true, false, TEST_AUTO_FLOOR },
		{ "batch:4+:PID", NULL, true, true, false, TEST_AUTO_FLOOR },
		{ "batch:32:PID", NULL, true, true, false,
		  STEP_BATCH_MOST_SLOTS },
		{ "thin:PID", NULL, true, false, false, 0u },
		/* set by hand: no PID, another process's, out of range, or where it does not apply */
		{ "batch:4", NULL, false, false, false, 0u },
		{ "batch:4:1", NULL, false, false, false, 0u },
		{ "batch:33:PID", NULL, false, false, false, 0u },
		{ "batch:1:PID", NULL, false, false, false, 0u },
		{ "batch:x:PID", NULL, false, false, false, 0u },
		{ "batch:4++:PID", NULL, false, false, false, 0u },
		{ "batch:+4:PID", NULL, false, false, false, 0u },
		{ "batch:4:PID", "--session_slots=1", false, false, false, 0u },
		{ "batch:4:PID", "--pipeline_steps=2", false, false, false,
		  0u },
		{ "thin:PID", "--concurrency=single", false, false, false, 0u }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++)
		passed = batch_auto_case(cases[index].word, cases[index].extra,
					 cases[index].expands,
					 cases[index].batch_row ? batch : thin,
					 cases[index].auto_named ? batch : NULL,
					 cases[index].floor) &&
			 passed;
	return passed;
}

/* A concurrency=multiple serve of 9 to 32 sessions with a word its BATCH set does not take (here --pipeline_steps=2):
 * the first run's words are refused by the parser and name the rerun (thin_if_refused); "thin:PID" then inserts the
 * concurrency=balanced row, whose words parse, and the axes line says why. Without such a word, or with one step's
 * sessions or fewer, nothing changes: up to 8 the words stay refused, and the rerun word is refused where it does not
 * apply. */
#define TEST_THIN_WORD "thin:PID"
#define TEST_REFUSED_LINE                                                                                      \
	"axes concurrency=multiple: BATCH was asked for, but its set was refused beside this command's words " \
	"or does not hold its sessions (the line above says which): thin steps, the concurrency=balanced row\n"
static bool batch_refused_case(const char *slots, const char *extra,
			       const char *word, bool expands, bool parses,
			       bool batch_row, bool thin_if_refused)
{
	char program[] = "anemone", serve[] = "serve",
	     placement[] = "--placement=tp4_exl3",
	     multiple[] = "--concurrency=multiple", tables[] = "tables",
	     weights[] = "weights", count_word[TEST_OPTION_BYTES],
	     given[TEST_OPTION_BYTES], made[TEST_OPTION_BYTES];
	(void)snprintf(count_word, sizeof(count_word), "%s", slots);
	(void)snprintf(given, sizeof(given), "%s", extra);
	(void)snprintf(made, sizeof(made), "%s%ld", AXIS_BATCH_AUTO_THIN,
		       (long)getpid());
	char *arguments[] = { program,	  serve, placement, multiple,
			      count_word, given, tables,    weights };
	if (word != NULL ? setenv(AXIS_BATCH_AUTO_ENVIRONMENT, made, 1) != 0 :
			   unsetenv(AXIS_BATCH_AUTO_ENVIRONMENT) != 0)
		return false;
	struct axis_arguments_record expanded = { 0 };
	const bool expanded_ok =
		axis_expand((int)(sizeof(arguments) / sizeof(arguments[0])),
			    arguments, &expanded);
	bool passed = expanded_ok == expands &&
		      getenv(AXIS_BATCH_AUTO_ENVIRONMENT) == NULL;
	if (expanded_ok) {
		char *log_text = NULL;
		size_t log_bytes = 0;
		FILE *const log = open_memstream(&log_text, &log_bytes);
		if (log != NULL)
			axis_log(&expanded, log);
		passed = log != NULL && fclose(log) == 0 && passed &&
			 (strstr(log_text, TEST_REFUSED_LINE) != NULL) ==
				 (word != NULL) &&
			 expanded.batch_refused == (word != NULL) &&
			 expanded.thin_if_refused == thin_if_refused &&
			 (expanded.slots_unmet != NULL) == (word != NULL) &&
			 expanded.batch_auto == NULL &&
			 (expanded.choice->serve_slots_most != 0u) ==
				 batch_row &&
			 parse_arguments(expanded.count, expanded.values) ==
				 parses;
		free(log_text);
	}
	axis_arguments_free(&expanded);
	if (!passed)
		(void)fprintf(stderr, "failed BATCH refused: %s %s %s\n", slots,
			      extra, word != NULL ? word : "");
	return passed;
}

static bool batch_refused_cases(void)
{
	static const struct {
		const char *slots, *extra, *word;
		bool expands, parses, batch_row, thin_if_refused;
	} cases[] = {
		{ "--session_slots=12", "--pipeline_steps=2", NULL, true, false,
		  true, true },
		{ "--session_slots=12", "--pipeline_steps=2", TEST_THIN_WORD,
		  true, true, false, false },
		{ "--session_slots=32", "--tp_images=1", NULL, true, false,
		  true, true },
		{ "--session_slots=32", "--tp_images=1", TEST_THIN_WORD, true,
		  true, false, false },
		{ "--session_slots=12", "--pipeline_steps=1", NULL, true, true,
		  true, true },
		{ "--session_slots=8", "--pipeline_steps=2", NULL, true, false,
		  true, false },
		{ "--session_slots=8", "--pipeline_steps=2", TEST_THIN_WORD,
		  false, false, false, false },
		{ "--session_slots=max", "--pipeline_steps=2", NULL, true,
		  false, true, false },
		{ TEST_ABOVE_BATCH_SLOTS, "--pipeline_steps=2", TEST_THIN_WORD,
		  false, false, false, false },
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]);
	     index++) {
		(void)fflush(stdout);
		const pid_t child = fork(); /* a process parses once */
		if (child == 0)
			_exit(batch_refused_case(
				      cases[index].slots, cases[index].extra,
				      cases[index].word, cases[index].expands,
				      cases[index].parses,
				      cases[index].batch_row,
				      cases[index].thin_if_refused) ?
				      0 :
				      1);
		int status = 0;
		passed = child > 0 && waitpid(child, &status, 0) == child &&
			 WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
			 passed;
	}
	return passed;
}

/* TP4_EXL3 concurrency=multiple on serve at the 1M default runs its BATCH set (up to 32 sessions) at the most
 * sessions that fit, here cards with room for one session's BATCH arenas, which it resolves by its own bisection; its
 * menu then holds one session's programs (batch_menu_trim). A count above BATCH's 32 runs the concurrency=balanced row
 * (thin steps, no BATCH knob), and the fit line names the row, the count, the context and BATCH's most. An explicit
 * count's line names the count it serves. */
static bool batch_slots_note_case(void)
{
	char program[] = "anemone", serve[] = "serve",
	     placement[] = "--placement=tp4_exl3",
	     multiple[] = "--concurrency=multiple", tables[] = "tables",
	     weights[] = "weights", above[] = TEST_ABOVE_BATCH_SLOTS;
	char *arguments[] = { program,	serve,	placement,
			      multiple, tables, weights };
	char *arguments_above[] = { program, serve,  placement, multiple,
				    above,   tables, weights };
	static const struct tensor_fit_split split = {
		"--placement=tp4_exl3",
		DS41F_TEST_MODEL_V41_CHANGE_EXL3,
		DS41F_TP4_RANKS,
		false,
		{ NULL }
	};
	size_t rows = 0;
	const struct axis_choice *const choices = axis_choices_entry(&rows);
	const struct axis_choice *const batch =
		find_choice(choices, rows, "balanced", "balanced", "multiple",
			    "balanced", "tp4_exl3");
	const struct axis_choice *const thin =
		find_choice(choices, rows, "balanced", "balanced", "balanced",
			    "balanced", "tp4_exl3");
	struct axis_arguments_record expanded = { 0 }, expanded_above = { 0 };
	bool passed =
		batch != NULL && thin != NULL &&
		batch->serve_slots_most == STEP_BATCH_MOST_SLOTS &&
		axis_expand((int)(sizeof(arguments_above) /
				  sizeof(arguments_above[0])),
			    arguments_above, &expanded_above) &&
		expanded_above.choice == thin &&
		expanded_above.slots_unmet == batch &&
		axis_expand((int)(sizeof(arguments) / sizeof(arguments[0])),
			    arguments, &expanded) &&
		expanded.choice == batch && expanded.slots_unmet == NULL &&
		expanded.batch_auto == NULL && expanded.batch_floor == 0u &&
		parse_arguments(expanded.count, expanded.values) &&
		batch_rows[0] == LINEAR_MAXIMUM_ROWS && session_slots_max &&
		context_tokens == TEST_OWNER_CONTEXT_TOKENS;

	card_count = split.cards;
	const struct ds41f_test_model_v41_change change = {
		.kind = split.pack_kind
	};
	passed = passed &&
		 ds41f_test_model_v41_draft_pack_open(change, &pack) ==
			 STATUS_OK;
	uint32_t *const card_of_unit =
		passed ? calloc(pack_header_of(pack)->unit_count,
				sizeof(*card_of_unit)) :
			 NULL;
	const uint64_t kept =
		(uint64_t)card_memory_kept_free_mib * BYTES_PER_MIB;
	uint64_t roomy[BACKEND_MAXIMUM_CARDS], one[BACKEND_MAXIMUM_CARDS],
		room[BACKEND_MAXIMUM_CARDS] = { 0 },
		arenas[BACKEND_MAXIMUM_CARDS];
	for (uint32_t card = 0; card < BACKEND_MAXIMUM_CARDS; card++)
		roomy[card] = TEST_TP_FIT_ROOMY_BYTES;
	uint32_t ended = 0;
	session_slots_max = false;
	passed = passed && card_of_unit != NULL &&
		 tensor_fit(&split, roomy, 1u, card_of_unit, &ended, one) ==
			 STATUS_OK;
	/* a BATCH plan also keeps its step graphs out of the budget (ds41f_tp_model.c) */
	for (uint32_t card = 0; passed && card < split.cards; card++)
		room[card] =
			one[card] + BACKEND_CUDA_MEMORY_RESERVED_BYTES +
			ds41f_tp_batch_graph_bytes(effective_row_capacity(),
						   prefill_tail_rows) +
			kept;
	session_slots_max = true;
	passed = passed &&
		 tensor_fit(&split, room, SERVING_SLOTS_MOST, card_of_unit,
			    &ended, arenas) == STATUS_OK &&
		 ended == 1u && batch_rows[0] == LINEAR_MAXIMUM_ROWS &&
		 batch_rows[1] == 0u && batch_verifiers[0] == 1u;
	struct program_limits limits = options_limits();
	limits.session_capacity = ended;
	passed =
		passed &&
		fit_line_matches(
			ended, UINT32_MAX, &limits, &expanded,
			"1 session(s) fit at 1048576 tokens of context on this split; a shorter --context_tokens "
			"gives more\n") &&
		fit_line_matches(
			ended, UINT32_MAX, &limits, &expanded_above,
			"concurrency=multiple: 1 session(s) fit at 1048576 tokens of context on this split; a "
			"shorter --context_tokens gives more; BATCH serves at most 32\n");
	expanded_above.batch_refused = true;
	passed =
		passed &&
		fit_line_matches(
			ended, UINT32_MAX, &limits, &expanded_above,
			"concurrency=multiple: 1 session(s) fit at 1048576 tokens of context on this split; a "
			"shorter --context_tokens gives more; thin steps: BATCH was refused beside this command's "
			"words or holds fewer\n");
	/* an explicit count (the BATCH row as measured: 64K, 8 slots): the line names what it serves */
	session_slots_max = false;
	limits.context_token_limit = TEST_BATCH_CONTEXT_TOKENS;
	limits.session_capacity = TEST_BATCH_SESSIONS;
	passed =
		passed &&
		fit_line_matches(
			TEST_FIT_LINE_MOST, UINT32_MAX, &limits, NULL,
			"11 session(s) fit at 65536 tokens of context on this split; serving 8 (--session_slots); "
			"a shorter --context_tokens gives more\n");
	/* a split's served bound holds the count: the line names it, with no advice of a shorter context */
	passed =
		passed &&
		fit_line_matches(
			TEST_FIT_LINE_MOST, TEST_BATCH_SESSIONS, &limits, NULL,
			"11 session(s) fit at 65536 tokens of context on this split; serving 8 (--session_slots); "
			"this GPU split serves at most 8 at this context (its served bound)\n");
	free(card_of_unit);
	pack_close(pack);
	pack = NULL;
	axis_arguments_free(&expanded);
	axis_arguments_free(&expanded_above);
	return passed && batch_auto_cases(thin, batch) &&
	       batch_fallback_cases() && order_rung_cases() &&
	       batch_oracle_cases() && batch_back_cases() && rerun_line_cases();
}

static bool batch_slots_note_cases(void)
{
	axis_cases_run++;
	const pid_t child = fork();
	if (child == 0)
		_exit(batch_slots_note_case() ? 0 : 1);
	int status = 0;
	const bool passed = child > 0 && waitpid(child, &status, 0) == child &&
			    WIFEXITED(status) && WEXITSTATUS(status) == 0;
	if (!passed)
		(void)fputs("failed BATCH slot note: tp4_exl3 serve\n", stderr);
	return batch_refused_cases() && passed;
}

/* A refusal group given too little room, or none, writes none of its rows and says so (MODEL_GROUP_NO_ROOM), which
 * the cli refuses: the tensor group (its nine rows, room for MODEL_GROUP_MOST_REFUSALS) into room for one, and into
 * NULL. */
static bool refusal_group_room_cases(void)
{
	const struct engine_option_values values = { 0 };
	struct parse_refusal room[MODEL_GROUP_MOST_REFUSALS] = { 0 };
	const bool passed = ds41f_tensor_refusals(&values, room, 1u) ==
				    MODEL_GROUP_NO_ROOM &&
			    ds41f_tensor_refusals(&values, NULL,
						  MODEL_GROUP_MOST_REFUSALS) ==
				    MODEL_GROUP_NO_ROOM &&
			    ds41f_tensor_refusals(&values, room,
						  MODEL_GROUP_MOST_REFUSALS) !=
				    MODEL_GROUP_NO_ROOM;
	if (!passed)
		(void)fputs("failed refusal group room\n", stderr);
	return passed;
}

/* A check of main's that prints nothing of its own: its name on a failure. */
static bool reported(bool passed, const char *what)
{
	if (!passed)
		(void)fprintf(stderr, "failed %s\n", what);
	return passed;
}

int main(void)
{
	size_t count = 0;
	const struct axis_choice *choices = axis_choices_entry(&count);
	const size_t categories =
		sizeof(category_values) / sizeof(category_values[0]);
	const size_t exactnesses =
		sizeof(exactness_values) / sizeof(exactness_values[0]);
	const size_t concurrencies =
		sizeof(concurrency_values) / sizeof(concurrency_values[0]);
	const size_t focuses = sizeof(focus_values) / sizeof(focus_values[0]);
	bool passed = prompt_token_ids_cases() && refusal_group_room_cases() &&
		      compatible_fast_plans(choices, count) &&
		      count == TEST_SPLITS * categories * exactnesses *
				       concurrencies * focuses;
	if (!passed)
		(void)fputs("failed table shape, fast plans or prompt ids\n",
			    stderr);
	for (size_t index = 0; index < count; index++) {
		const struct axis_choice *choice = &choices[index];
		const bool available = choice->hold[0] == '\0';
		/* A selector is never a substitute for a missing numerical/runtime
		 * dependency: exactly these rows are held. */
		if (available == row_held(choice)) {
			(void)fprintf(stderr, "failed hold: %s/%s/%s/%s %s\n",
				      choice->value[TEST_CATEGORY],
				      choice->value[TEST_EXACTNESS],
				      choice->value[TEST_CONCURRENCY],
				      choice->value[TEST_FOCUS],
				      choice->gpu_split);
			passed = false;
		}
		/* PP5 rows run as the default split and with explicit placement. */
		const bool default_split = strcmp(choice->gpu_split, "pp5") ==
					   0;
		for (unsigned explicit_split = default_split ? 0u : 1u;
		     explicit_split <= 1u; explicit_split++) {
			struct axis_test_case test = {
				.choice = choice,
				.command = "generate",
				.placement = explicit_split != 0 ?
						     choice->gpu_split :
						     NULL,
				.expand_expected = available,
				.parse_expected = available,
				.placement_expected = available,
				.batch_expected = available
			};
			passed = isolated_tuple_case(&test) && passed;
			test.command = "serve";
			test.extras_first = true;
			passed = isolated_tuple_case(&test) && passed;
			/* A row whose set applies on serve up to one count (TP4_EXL3 multiple's
			 * BATCH up to 32) runs it at 8 as measured, with its whole geometry checked */
			if (available && choice->serve_slots_most != 0u) {
				struct axis_test_case batch = test;
				batch.extra[0] = TEST_BATCH_SLOTS;
				batch.extra[1] = TEST_BATCH_CONTEXT;
				batch.destination = TEST_BATCH_GEOMETRY;
				passed = isolated_tuple_case(&batch) && passed;
			}
			if (!available || !original_recipe_row(choice) ||
			    !row_value(choice, TEST_FOCUS, "decode"))
				continue;
			for (unsigned order = 0; order < TEST_OPTION_ORDERS;
			     order++) {
				for (unsigned command = 0;
				     command < TEST_OPTION_ORDERS; command++) {
					test.command = command == 0 ?
							       "generate" :
							       "serve";
					test.extras_first = order != 0;
					test.extra[0] =
						"--draft_session_acceptance=6";
					test.destination =
						TEST_SESSION_OVERRIDE;
					passed = isolated_tuple_case(&test) &&
						 passed;
				}
			}
		}
	}
	if (!rows_unique(choices, count)) {
		(void)fputs("failed row uniqueness\n", stderr);
		passed = false;
	}
	const struct axis_choice *single = find_choice(choices, count, "code",
						       "balanced", "single",
						       "decode", "tp4_exl3");
	const struct axis_choice *multiple = find_choice(choices, count, "code",
							 "balanced", "multiple",
							 "decode", "tp4_exl3");
	const struct axis_choice *adaptive =
		find_choice(choices, count, "structured", "balanced",
			    "multiple", "prefill", "tp4_exl3");
	if (single == NULL || multiple == NULL || adaptive == NULL) {
		passed = false;
	} else {
		const struct axis_test_case overrides[] = {
			{ adaptive,
			  "serve",
			  { "--batch_step_us=0", TEST_BATCH_SLOTS },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_BATCH_MENU_OFF,
			  "tp4_exl3" },
			{ adaptive,
			  "generate",
			  { "--batch_step_us=0" },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_BATCH_MENU_OFF,
			  "tp4_exl3" },
			{ adaptive,
			  "serve",
			  { "--batch_step_us=19500,0", TEST_BATCH_SLOTS },
			  false,
			  true,
			  false,
			  true,
			  true,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ single,
			  "serve",
			  { "--wide_rows=1024" },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_WIDE_ROWS,
			  "tp4_exl3" },
			{ single,
			  "generate",
			  { "--draft_policy=1" },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_DRAFT_POLICY,
			  "tp4_exl3" },
			{ single,
			  "generate",
			  { "--speculative_depth=6", "--draft_block=7" },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_DRAFT_DEPTH,
			  "tp4_exl3" },
			{ single,
			  "generate",
			  { "--draft=lookup" },
			  false,
			  true,
			  true,
			  false,
			  true,
			  TEST_SPECULATIVE_LOOKUP,
			  "tp4_exl3" },
			{ single,
			  "generate",
			  { "--speculative=0" },
			  false,
			  true,
			  true,
			  false,
			  true,
			  TEST_SPECULATIVE_OFF,
			  "tp4_exl3" },
			{ single,
			  "serve",
			  { "--numerics=exact" },
			  false,
			  true,
			  true,
			  false,
			  true,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ single,
			  "serve",
			  { "--pro_emulation=1" },
			  false,
			  true,
			  true,
			  false,
			  true,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ single,
			  "serve",
			  { "--wide_rows=1024", "--wide_rows=2048" },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--pipeline_steps=2", TEST_BATCH_SLOTS },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--batch_draft_rows=0", TEST_BATCH_SLOTS },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			/* BATCH serves up to 8 sessions (2 Dec): one slot and max run it too; above 8 the
			 * concurrency=balanced row */
			{ multiple,
			  "serve",
			  { "--session_slots=1" },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--session_slots=max" },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			/* as measured: 64K context and 8 slots run BATCH */
			{ multiple,
			  "serve",
			  { "--context_tokens=65536", TEST_BATCH_SLOTS },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_BATCH_AT_EIGHT,
			  "tp4_exl3" },
			{ multiple,
			  "generate",
			  { "--batch_verifiers=8" },
			  false,
			  true,
			  true,
			  true,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--prefill_decode_rows=0", TEST_BATCH_SLOTS },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_DECODE_ROWS,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--prefill_decode_rounds=4", TEST_BATCH_SLOTS },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_DECODE_ROUNDS,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--prefill_decode_rows=128", TEST_BATCH_SLOTS },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--prefill_decode_rows=1024",
			    "--chunks_in_flight=2", TEST_BATCH_SLOTS },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ multiple,
			  "serve",
			  { "--prefill_decode_rows=1024",
			    "--prefill_fast_plan=1", TEST_BATCH_SLOTS },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" },
			{ single,
			  "load",
			  { NULL },
			  false,
			  false,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_exl3" }
		};
		for (size_t index = 0;
		     index < sizeof(overrides) / sizeof(overrides[0]); index++)
			for (unsigned order = 0; order < TEST_OPTION_ORDERS;
			     order++) {
				struct axis_test_case test = overrides[index];
				test.extras_first = order != 0u;
				passed = isolated_tuple_case(&test) && passed;
			}
	}
	const struct axis_choice *original_single_choice =
		find_choice(choices, count, "code", "balanced", "single",
			    "decode", "tp4_pro");
	const struct axis_choice *original_multiple_choice =
		find_choice(choices, count, "code", "balanced", "multiple",
			    "decode", "pp5");
	if (original_single_choice == NULL ||
	    original_multiple_choice == NULL) {
		passed = false;
	} else {
		const struct axis_test_case layout_cases[] = {
			{ original_multiple_choice,
			  "serve",
			  { "--layout=" TEST_LAYOUT_OVERRIDE },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_LAYOUT,
			  NULL },
			{ original_multiple_choice,
			  "generate",
			  { "--layout=" TEST_LAYOUT_OVERRIDE },
			  false,
			  true,
			  true,
			  true,
			  true,
			  TEST_LAYOUT,
			  NULL },
			{ original_multiple_choice,
			  "serve",
			  { "--placement=tp4_pro" },
			  false,
			  false,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  NULL },
			{ original_single_choice,
			  "serve",
			  { "--layout=" TEST_LAYOUT_OVERRIDE },
			  false,
			  true,
			  false,
			  false,
			  false,
			  TEST_UNCHANGED,
			  "tp4_pro" }
		};
		for (size_t index = 0;
		     index < sizeof(layout_cases) / sizeof(layout_cases[0]);
		     index++)
			for (unsigned order = 0; order < TEST_OPTION_ORDERS;
			     order++) {
				struct axis_test_case test =
					layout_cases[index];
				test.extras_first = order != 0u;
				passed = isolated_tuple_case(&test) && passed;
			}
	}
	passed = isolated_raw_case(NULL, 0u, true, true, true) && passed;
	for (enum raw_token_cli_case test = RAW_TOKEN_VALID;
	     test < RAW_TOKEN_CLI_CASES; test++)
		passed = isolated_raw_token_cli_case(test) && passed;
	const char *trace_zero[] = { "--draft_trace=0" };
	const char *trace_one[] = { "--draft_trace=1" };
	const char *trace_two[] = { "--draft_trace=2" };
	passed = isolated_raw_case(trace_zero, 1u, true, true, true) && passed;
	passed = isolated_raw_case(trace_one, 1u, true,
				   TIMING_HOOKS_ENABLED != 0, true) &&
		 passed;
	passed = isolated_raw_case(trace_two, 1u, true, false, true) && passed;
	const char *const removed[] = { "--profile=balanced" };
	passed = isolated_raw_case(removed, 1u, true, false, true) && passed;
	const char *const malformed[] = {
		"--category=",	      "--category=CODE",
		"--category=unknown", "--exactness=reference",
		"--exactness=",	      "--concurrency=c8",
		"--concurrency=",     "--focus=fast",
		"--focus=Decode",     "--focus="
	};
	for (size_t index = 0; index < sizeof(malformed) / sizeof(malformed[0]);
	     index++)
		passed = isolated_raw_case(&malformed[index], 1u, false, false,
					   false) &&
			 passed;
	const char *const duplicate_same[] = { "--category=code",
					       "--category=code" };
	const char *const duplicate_different[] = { "--exactness=balanced",
						    "--exactness=fast" };
	passed = isolated_raw_case(duplicate_same,
				   sizeof(duplicate_same) /
					   sizeof(duplicate_same[0]),
				   false, false, false) &&
		 passed;
	passed = isolated_raw_case(duplicate_different,
				   sizeof(duplicate_different) /
					   sizeof(duplicate_different[0]),
				   false, false, false) &&
		 passed;
	const char *const exact_partial[] = { "--exactness=exact" };
	const char *const fast_partial[] = { "--exactness=fast" };
	const struct axis_choice *reference = find_choice(
		choices, count, "code", "exact", "single", "decode", "pp5");
	passed = reported(reference_raw_recipe_cases(reference),
			  "reference raw recipe cases") &&
		 passed;
	passed = reported(raw_default_cases(), "raw default cases") && passed;
	const bool reference_available = reference != NULL &&
					 reference->hold[0] == '\0';
	if (reference != NULL) {
		const char *const unsupported[] = { "--prefix_reuse=1",
						    "--prefix_reuse_exact=1",
						    "--session_fork=1" };
		for (size_t index = 0;
		     index < sizeof(unsupported) / sizeof(unsupported[0]);
		     index++) {
			const struct axis_test_case test = {
				.choice = reference,
				.command = "serve",
				.extra = { unsupported[index] }
			};
			passed = isolated_tuple_case(&test) && passed;
		}
	}
	passed = isolated_raw_case(exact_partial, 1u, reference_available,
				   reference_available, false) &&
		 passed;
	const char *const unsupported_reference[][TEST_EXTRA_CAPACITY] = {
		{ "--exactness=exact", "--concurrency=multiple" },
		{ "--exactness=exact", "--concurrency=balanced" },
		{ "--exactness=exact", "--category=vision" },
		{ "--exactness=exact", "--official_reference=0" },
		{ "--exactness=exact", "--official_hc_rows=0" },
		{ "--exactness=exact", "--rows=8" },
		{ "--exactness=exact", "--wide_rows=1024" },
		{ "--exactness=exact", "--placement=tp4_pro" },
		{ "--exactness=exact", "--speculative=2" },
		{ "--exactness=exact", "--draft=2" },
		{ "--exactness=exact", "--pro_emulation=1" }
	};
	for (size_t index = 0; index < sizeof(unsupported_reference) /
					       sizeof(unsupported_reference[0]);
	     index++)
		passed = isolated_raw_case(unsupported_reference[index],
					   TEST_REFERENCE_SELECTOR_OPTIONS,
					   false, false, false) &&
			 passed;
	const char *const matching_reference[] = { "--exactness=exact",
						   "--official_reference=1",
						   "--rows=1" };
	passed = isolated_raw_case(matching_reference,
				   sizeof(matching_reference) /
					   sizeof(matching_reference[0]),
				   reference_available, reference_available,
				   false) &&
		 passed;
	const char *const sampled_reference[] = { "--exactness=exact",
						  "--temperature=0.7" };
	passed = isolated_raw_case(sampled_reference,
				   sizeof(sampled_reference) /
					   sizeof(sampled_reference[0]),
				   reference_available, reference_available,
				   false) &&
		 passed;
	const char *const greedy_reference[] = { "--exactness=exact",
						 "--temperature=0" };
	passed = isolated_raw_case(
			 greedy_reference,
			 sizeof(greedy_reference) / sizeof(greedy_reference[0]),
			 reference_available, reference_available, false) &&
		 passed;
	const char *const ordinary_sampling[] = { "--temperature=0.7" };
	passed = isolated_raw_case(ordinary_sampling, 1u, true, true, true) &&
		 passed;
	const char *const bad_reference[] = { "--official_reference=2" };
	passed = isolated_raw_case(bad_reference, 1u, true, false, true) &&
		 passed;
	passed = isolated_raw_case(fast_partial, 1u, true, true, false) &&
		 passed;
	/* the pool's FP4 records: PP5 and the TP4 splits of a map, in the reference order on the cards' own
	 * arithmetic alone */
	const char *const records_refused[][TEST_REFERENCE_SELECTOR_OPTIONS] = {
		{ "--attention_pool_fp4=1", "--placement=tp4_pro" },
		{ "--attention_pool_fp4=1", "--linear_order=0" },
		{ "--attention_pool_fp4=1", "--pro_emulation=1" },
		{ "--attention_pool_fp4=1", "--official_reference=1" },
		{ "--index_keys_fp4=1", "--placement=tp4_pro" },
		{ "--index_keys_fp4=1", "--official_reference=1" }
	};
	for (size_t index = 0;
	     index < sizeof(records_refused) / sizeof(records_refused[0]);
	     index++)
		passed = isolated_raw_case(records_refused[index],
					   TEST_REFERENCE_SELECTOR_OPTIONS,
					   true, false, false) &&
			 passed;
	const char *const records_raw[] = { "--attention_pool_fp4=1" };
	passed = isolated_raw_case(records_raw, 1u, true, true, false) &&
		 passed;
	const char *const key_records_raw[] = { "--index_keys_fp4=1" };
	passed = isolated_raw_case(key_records_raw, 1u, true, true, false) &&
		 passed;
	const char *const records_of_map[][TEST_REFERENCE_SELECTOR_OPTIONS] = {
		{ "--attention_pool_fp4=1", "--placement=tp4_exl3" },
		{ "--attention_pool_fp4=1", "--placement=tp4_a4nx" },
		{ "--attention_pool_fp4=1", "--placement=tp4_fitq" },
		{ "--index_keys_fp4=1", "--placement=tp4_exl3" },
		{ "--index_keys_fp4=1", "--placement=tp4_a4nx" },
		{ "--index_keys_fp4=1", "--placement=tp4_fitq" }
	};
	for (size_t index = 0;
	     index < sizeof(records_of_map) / sizeof(records_of_map[0]);
	     index++)
		passed = isolated_raw_case(records_of_map[index],
					   TEST_REFERENCE_SELECTOR_OPTIONS,
					   true, true, false) &&
			 passed;
	const char *const common_fast[] = { "--placement=tp4_exl3",
					    "--category=structured",
					    "--exactness=fast",
					    "--concurrency=single" };
	passed = isolated_raw_case(common_fast,
				   sizeof(common_fast) / sizeof(common_fast[0]),
				   true, true, false) &&
		 passed;
	/* A cap stops at the knob's parser least: a raw --rows=1 --speculative=0 caps the
	 * base's inert --draft_positions to 1, not 0; code's --draft_block 7 at --rows=4 to 5, not 3 */
	const char *const raw_serial[] = { "--rows=1", "--speculative=0" };
	passed = isolated_raw_case(raw_serial,
				   sizeof(raw_serial) / sizeof(raw_serial[0]),
				   true, true, true) &&
		 passed;
	const char *const code_four_rows[] = { "--category=code", "--rows=4" };
	passed = isolated_raw_case(code_four_rows,
				   sizeof(code_four_rows) /
					   sizeof(code_four_rows[0]),
				   true, true, false) &&
		 passed;
	const char *const raw_head[] = { "--original_head_offload=2" };
	passed = isolated_raw_case(raw_head, 1u, true, true, true) && passed;
	const struct axis_choice *banked =
		find_choice(choices, count, "balanced", "balanced", "single",
			    "decode", "tp4_pro");
	if (banked == NULL) {
		passed = false;
	} else {
		for (unsigned order = 0; order < TEST_OPTION_ORDERS; order++) {
			struct axis_test_case fallback = {
				.choice = banked,
				.command = "serve",
				.extra = { "--original_head_offload=0" },
				.extras_first = order != 0,
				.expand_expected = true,
				.parse_expected = true,
				.placement_expected = true,
				.batch_expected = true,
				.destination = TEST_HEAD_OFF,
				.placement = "tp4_pro"
			};
			passed = isolated_tuple_case(&fallback) && passed;
			fallback.extra[0] = "--metrics=1";
			fallback.parse_expected = true;
			fallback.destination = TEST_TP_METRICS_ON;
			passed = isolated_tuple_case(&fallback) && passed;
		}
	}
	const char *const banked_partial[] = { "--category=balanced",
					       "--exactness=balanced",
					       "--focus=decode" };
	passed = isolated_raw_case(banked_partial,
				   sizeof(banked_partial) /
					   sizeof(banked_partial[0]),
				   true, true, false) &&
		 passed;
	const char *const inherited_original[] = { "--category=code",
						   "--exactness=balanced",
						   "--concurrency=single",
						   "--focus=decode" };
	const char *const original_tp[] = {
		"--category=code", "--exactness=balanced",
		"--concurrency=single", "--focus=decode", "--placement=tp4_pro"
	};
	passed = isolated_raw_case(inherited_original,
				   sizeof(inherited_original) /
					   sizeof(inherited_original[0]),
				   true, true, false) &&
		 passed;
	passed = isolated_raw_case(original_tp,
				   sizeof(original_tp) / sizeof(original_tp[0]),
				   true, true, false) &&
		 passed;
	const char *const exl3_code_partial[] = { "--category=code",
						  "--placement=tp4_exl3" };
	passed = isolated_raw_case(exl3_code_partial,
				   sizeof(exl3_code_partial) /
					   sizeof(exl3_code_partial[0]),
				   true, true, false) &&
		 passed;
	/* Refusals: a split without a table and a value its table holds. */
	const char *const refused_partials[][TEST_EXTRA_CAPACITY] = {
		{ "--placement=tp5", "--category=code" },
		{ "--placement=tp2_pp2_pro", "--focus=decode" },
		{ "--placement=tp2_single_single_pro", "--category=prose" },
		{ "--placement=tp4_pro", "--concurrency=multiple" },
		{ "--placement=tp4_pro", "--exactness=exact" }
	};
	for (size_t index = 0;
	     index < sizeof(refused_partials) / sizeof(refused_partials[0]);
	     index++)
		passed = isolated_raw_case(refused_partials[index],
					   TEST_REFERENCE_SELECTOR_OPTIONS,
					   false, false, false) &&
			 passed;
	/* Each partial tuple lands on the row with balanced on its unset axes. */
	const struct {
		const char *options[TEST_EXTRA_CAPACITY];
		const char *value[TEST_AXES], *split;
	} partial_rows[] = {
		{ { "--exactness=exact" },
		  { "balanced", "exact", "single", "balanced" },
		  "pp5" },
		{ { "--exactness=fast" },
		  { "balanced", "fast", "balanced", "balanced" },
		  "pp5" },
		{ { "--category=balanced", "--focus=decode" },
		  { "balanced", "balanced", "balanced", "decode" },
		  "pp5" },
		{ { "--placement=tp4_pro", "--category=code" },
		  { "code", "balanced", "balanced", "balanced" },
		  "tp4_pro" },
		{ { "--placement=tp4_exl3", "--category=code" },
		  { "code", "balanced", "balanced", "balanced" },
		  "tp4_exl3" },
		{ { "--placement=tp4_exl3", "--category=prose",
		    "--concurrency=single" },
		  { "prose", "balanced", "single", "balanced" },
		  "tp4_exl3" },
		{ { "--placement=tp4_exl3", "--concurrency=multiple" },
		  { "balanced", "balanced", "multiple", "balanced" },
		  "tp4_exl3" },
		/* layer drafting on concurrency=balanced, which repeats THIN */
		{ { "--placement=tp4_exl3", "--focus=decode" },
		  { "balanced", "balanced", "balanced", "decode" },
		  "tp4_exl3" },
		/* the table is keyed on the family too: --weights=exl3 alone takes TP4_EXL3's rows, each axis flag */
		{ { "--weights=exl3", "--category=code" },
		  { "code", "balanced", "balanced", "balanced" },
		  "tp4_exl3" },
		{ { "--weights=exl3", "--exactness=fast" },
		  { "balanced", "fast", "balanced", "balanced" },
		  "tp4_exl3" },
		{ { "--weights=exl3", "--concurrency=multiple" },
		  { "balanced", "balanced", "multiple", "balanced" },
		  "tp4_exl3" },
		{ { "--weights=exl3", "--focus=decode" },
		  { "balanced", "balanced", "balanced", "decode" },
		  "tp4_exl3" },
		{ { "--weights=original", "--focus=decode" },
		  { "balanced", "balanced", "balanced", "decode" },
		  "pp5" }
	};
	for (size_t index = 0;
	     index < sizeof(partial_rows) / sizeof(partial_rows[0]); index++) {
		const struct axis_choice *const row =
			find_choice(choices, count,
				    partial_rows[index].value[TEST_CATEGORY],
				    partial_rows[index].value[TEST_EXACTNESS],
				    partial_rows[index].value[TEST_CONCURRENCY],
				    partial_rows[index].value[TEST_FOCUS],
				    partial_rows[index].split);
		size_t options = 0;
		while (options < TEST_EXTRA_CAPACITY &&
		       partial_rows[index].options[options] != NULL)
			options++;
		passed = row != NULL &&
			 isolated_partial_case(partial_rows[index].options,
					       options, row, NULL) &&
			 passed;
	}
	/* A family the split does not run refuses, naming both (never the other family's table). */
	static const struct {
		const char *options[TEST_EXTRA_CAPACITY], *refusal;
	} family_refusals[] = {
		{ { "--weights=original", "--placement=tp4_exl3",
		    "--category=code" },
		  "--weights=original conflicts with GPU split tp4_exl3, whose table runs exl3 weights" },
		{ { "--weights=exl3", "--placement=pp5", "--category=code" },
		  "--weights=exl3 conflicts with GPU split pp5, whose table runs original weights" },
		/* a value that names no family is refused as such, not as a conflict */
		{ { "--weights=EXL3", "--focus=decode", "--category=code" },
		  "axes refused: --weights=EXL3 is not original or exl3" },
		{ { "--weights=", "--focus=decode", "--category=code" },
		  "axes refused: --weights= is not original or exl3" }
	};
	for (size_t index = 0;
	     index < sizeof(family_refusals) / sizeof(family_refusals[0]);
	     index++)
		passed =
			isolated_partial_case(family_refusals[index].options,
					      TEST_EXTRA_CAPACITY, NULL,
					      family_refusals[index].refusal) &&
			passed;
	static const char *const untabled[] = { "tp5", "tp2_pp2_pro",
						"tp2_single_single_pro" };
	for (size_t index = 0; index < sizeof(untabled) / sizeof(untabled[0]);
	     index++) {
		char placement[TEST_PLACEMENT_BYTES], reason[TEST_LOG_CAPACITY];
		const int placement_bytes =
			snprintf(placement, sizeof(placement), "--placement=%s",
				 untabled[index]);
		const int reason_bytes = snprintf(
			reason, sizeof(reason),
			"axes refused: GPU split %s has no axis table; the tables are %s.",
			untabled[index], TEST_SPLIT_NAMES);
		const char *const options[] = { placement, "--category=code" };
		passed = placement_bytes > 0 &&
			 (size_t)placement_bytes < sizeof(placement) &&
			 reason_bytes > 0 &&
			 (size_t)reason_bytes < sizeof(reason) &&
			 isolated_partial_case(
				 options, sizeof(options) / sizeof(options[0]),
				 NULL, reason) &&
			 passed;
	}
	for (enum test_selection_boundary boundary = TEST_COMMON_PLAN;
	     boundary < TEST_SELECTION_BOUNDARIES; boundary++)
		passed = isolated_boundary_case(boundary) && passed;

	passed = reported(engram_parser_cases(), "engram parser cases") &&
		 passed;
	passed = reported(loader_readers_cases(), "loader readers cases") &&
		 passed;
	passed = reported(engram_profile_cases(), "engram profile cases") &&
		 passed;
	passed = reported(engram_fallback_cases(), "engram fallback cases") &&
		 passed;
	passed = reported(engram_steps_start_cases(false) &&
				  engram_steps_start_cases(true),
			  "engram steps start cases") &&
		 passed;
	passed = reported(sampling_parser_cases(), "sampling parser cases") &&
		 passed;
	passed = reported(isolated_prompt_chunks_cases(),
			  "isolated prompt chunks cases") &&
		 passed;
	passed = reported(thin_rounds_cases(), "thin rounds cases") && passed;
	passed = reported(raw_banked_qualification(false),
			  "raw banked qualification") &&
		 passed;
	passed = reported(raw_banked_qualification(true),
			  "raw banked qualification") &&
		 passed;
	passed = reported(scoped_help_case(choices, count),
			  "scoped help case") &&
		 passed;
	passed = clamp_cases() && passed;
	passed = reported(tensor_fit_cases(), "tensor fit cases") && passed;
	passed = reported(batch_slots_note_cases(), "batch slots note cases") &&
		 passed;
	passed = reported(raw_tp_depth_cases(), "raw tp depth cases") && passed;
	passed = reported(fix_1dec_cases(), "1 Dec fix cases") && passed;
	passed = reported(single_session_cases(), "single session cases") &&
		 passed;
	passed = reported(folder_identity_cases(), "folder identity cases") &&
		 passed;
	passed = reported(folder_knob_cases(), "folder knob cases") && passed;
	passed = reported(prefill_form_cases(), "prefill form cases") && passed;
	passed = reported(prefix_reuse_cases(), "prefix reuse cases") && passed;
	passed = reported(focus_knob_cases(), "focus knob cases") && passed;
	passed = reported(scale_bits_cases(), "expert scale bit cases") &&
		 passed;
	passed = reported(image_prefix_cases(), "image prefix cases") && passed;
	for (uint32_t digests = 0; digests < TEST_DIGESTS_CASES; digests++)
		passed = reported(state_digests_case((digests & 1u) != 0,
						     (digests >> 1u) != 0),
				  "state digests case") &&
			 passed;
	passed = reported(head_screen_cases(), "head screen cases") && passed;
	passed = reported(fitq2_original_from_cases(),
			  "fitq2_original_from cases") &&
		 passed;
	passed = reported(exl3_prefill_form_cases(),
			  "EXL3 prefill form cases") &&
		 passed;
	passed = reported(idle_step_cases(), "idle steps") && passed;
	passed = reported(lane_notice_case(), "the lane's notice") && passed;
	passed = reported(misplaced_knob_cases(), "misplaced knobs") && passed;
	passed =
		reported(several_users_depth_cases(), "several users' depth") &&
		passed;
	passed = reported(experiment_split_cases(), "experiment splits") &&
		 passed;
	passed = reported(fitq2_launch_cases(), "FITQ 2.0 launch cases") &&
		 passed;
	passed = reported(axis_text_cases(), "FITQ 2.0 axis text cases") &&
		 passed;
	passed = reported(scheduling_help_cases(), "scheduling help cases") &&
		 passed;
	passed = reported(pipeline_twin_cases(), "pipeline twin cases") &&
		 passed;
	passed = reported(borrowed_row_cases(), "borrowed axis row cases") &&
		 passed;
	passed = reported(rotation_default_cases(), "rotation default cases") &&
		 passed;
	passed = reported(batch_menu_cases(), "BATCH menu cases") && passed;
	passed = reported(batch_category_cases(),
			  "BATCH menu of a category cases") &&
		 passed;
	passed = reported(front_cases(), "settled front options") && passed;
	passed = reported(prompt_default_cases(),
			  "tail and share default cases") &&
		 passed;
	passed = reported(shared_chunks_cases(), "shared chunks cases") &&
		 passed;
	passed = reported(taper_cases(), "taper cases") && passed;
	passed = one_session_cases(find_choice(choices, count, "code", "exact",
					       "single", "decode", "pp5")) &&
		 passed;
	passed = reported(context_granule_cases(), "context granule cases") &&
		 passed;
	passed = batch_fit_cases() && passed;
	passed = reported(exl3_exact_cases(), "exl3 exact cases") && passed;
	(void)printf(
		"startup axes: %s (%zu table rows, %u cases, real parser/startup/verifier gates, no cards)\n",
		passed ? "PASS" : "FAIL", count, axis_cases_run);
	return passed ? 0 : 1;
}
