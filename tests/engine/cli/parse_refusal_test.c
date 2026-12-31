/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Every refusal of the command line names the refused option and why, in one line before the usage: a case for each
 * kind of refusal (no command, the option scan's four, the parser's own checks and each refusal table, capture's each
 * refusal and option value; generate takes no capture option), each through the real parser in a fresh child, so
 * every case starts from the cli's defaults. Then an explicit BATCH on the
 * TP4_EXL3 base (the documented EXL3 serve without its --pipeline_steps=1): the axes' inserted --pipeline_steps=2
 * yields to it, the parse runs one pipeline step and says so, and an explicit --pipeline_steps=2 is still refused.
 * And the usage a refused line prints, which is written in pieces, whole. */
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "engine/cli/cli_axes.h"
#include "engine/cli/cli_state.h"
#include "engine/cli/cli.h"
#include "support/test_no_model.h"

#define TEST_WORDS 64u
#define TEST_LOG_BYTES 16384u
#define TEST_USAGE_BYTES 131072u /* more than the usage's */

struct refusal_case {
	const char *words[TEST_WORDS];
	const char *message; /* the line the child's stderr must hold */
	bool parse_expected;
	bool axes; /* expanded as main.c does, the axis lines logged */
};

static unsigned cases_run;

/* The documented EXL3 BATCH serve (SERVER_PROFILE_COMMANDS.json's exl3_balanced) without --pipeline_steps=1,
 * then depth words and the two data files. */
#define EXL3_BATCH_SERVE                                                       \
	"serve", "--placement=tp4_exl3", "--numerics=relaxed",                 \
		"--tp_wire_bf16=1", "--cmp_order=reference",                   \
		"--linear_order=1", "--linear_profile=0", "--pro_emulation=0", \
		"--exl3_expert_parts=4", "--exl3_tc_moe=1", "--tp_head_mma=1", \
		"--tp_trunk_mma=1", "--tp_ordered_wide=1",                     \
		"--tp_head_shards=1", "--tp_head_stream=1",                    \
		"--tp_draft_shards=1", "--rows=8", "--full_steps=1",           \
		"--prefill_cone=1", "--chunks_in_flight=1", "--step_graphs=1", \
		"--speculative=2", "--draft=dspark", "--draft_block=5",        \
		"--draft_positions=5", "--card_memory_kept_free_mib=0",        \
		"--wide_rows=1024", "--batch_rows=8,8,12,12,16,24,32,48",      \
		"--batch_verifiers=1,2,2,4,4,4,8,8", "--batch_wide_head=1",    \
		"--batch_draft_rows=1", "--tp_draft_layers=1",                 \
		"--draft_learned_acceptance=1",                                \
		"--draft_session_acceptance=0", "--draft_base_us=14300",       \
		"--draft_tail_us=0", "--draft_row_us=690",                     \
		"--exl3_tc_product_blocks=0", "--tp_decode_round_once=0",      \
		"--reasoning_effort=0", "--context_tokens=65536",              \
		"--generated_tokens=65536", "--session_slots=8"
/* a TP4_EXL3 serve whose axes set the rest, and what the embedding on one card is told beside the draft's layers on
 * every card */
#define TP4_SERVE                                                      \
	"serve", "--placement=tp4_exl3", "--context_tokens=65536",     \
		"--session_slots=8"
#define EMBEDDING_REFUSED \
	"refused: --tp_replicated_embedding: 0 needs --tp_draft_layers=0 too: "
/* a TP4_EXL3 serve in the BF16 recipe whose prompts take steps, no chunks: its widest program is --rows' */
#define TP4_NARROW_SERVE                                                       \
	"serve", "--placement=tp4_exl3", "--numerics=relaxed",                 \
		"--tp_wire_bf16=1", "--cmp_order=reference",                   \
		"--linear_order=1", "--linear_profile=0", "--pro_emulation=0", \
		"--wide_rows=0", "--context_tokens=65536", "--session_slots=1"
/* capture's three required options */
#define CAPTURE_WORDS                                                     \
	"capture", "--capture_golden=golden", "--capture_cases=keys.txt", \
		"--capture_out=out"
#define CAPTURE_GREEDY "a capture draws greedily: the witnesses are T=0 draws\n"
#define CAPTURE_VALUE ": a value out of its range, or given twice\n"
#define YIELD_LINE \
	" --pipeline_steps (yields to the user's --batch_rows: BATCH runs one pipeline step)"

static bool child_case(const struct refusal_case *test)
{
	char program[] = "anemone";
	char *arguments[TEST_WORDS + 1u] = { program };
	char *copies[TEST_WORDS] = { 0 };
	int count = 1;
	bool passed = true;
	for (size_t index = 0; index < TEST_WORDS && test->words[index] != NULL;
	     index++) {
		copies[index] = strdup(test->words[index]);
		passed = passed && copies[index] != NULL;
		arguments[count++] = copies[index];
	}
	FILE *const diagnostic = tmpfile();
	const int saved = dup(STDERR_FILENO);
	passed = passed && diagnostic != NULL && saved >= 0 &&
		 dup2(fileno(diagnostic), STDERR_FILENO) == STDERR_FILENO;
	struct axis_arguments_record expanded = { 0 };
	const bool parsed = passed &&
			    (!test->axes ?
				     parse_arguments(count, arguments) :
				     axis_expand(count, arguments, &expanded) &&
					     parse_arguments(expanded.count,
							     expanded.values));
	if (test->axes)
		axis_log(&expanded, stderr);
	/* the explicit BATCH runs one pipeline step, never the base's two */
	passed = passed && parsed == test->parse_expected &&
		 (!parsed || !test->axes ||
		  (pipeline_steps == 1u && batch_rows[0] != 0));
	(void)fflush(stderr);
	passed = saved >= 0 && dup2(saved, STDERR_FILENO) == STDERR_FILENO &&
		 passed;
	char text[TEST_LOG_BYTES] = "";
	if (diagnostic != NULL) {
		passed = fseek(diagnostic, 0L, SEEK_SET) == 0 && passed;
		clearerr(diagnostic);
		text[fread(text, 1u, sizeof(text) - 1u, diagnostic)] = '\0';
		(void)fclose(diagnostic);
	}
	passed = passed && strstr(text, test->message) != NULL &&
		 (!test->axes || !parsed ||
		  strstr(text, "axes set --pipeline_steps=2") == NULL);
	if (!passed)
		(void)fprintf(stderr, "stderr was:\n%s", text);
	axis_arguments_free(&expanded);
	for (size_t index = 0; index < TEST_WORDS; index++)
		free(copies[index]);
	return passed;
}

/* The usage's first and last words, options on both sides of where a long piece was cut in two, and every bracket and
 * parenthesis it opens closed */
static bool usage_whole(void)
{
	static const char first[] = "usage: anemone load|generate|serve",
			  last[] = "       anemone --version\n";
	static const char *const named[] = { " --pipeline_steps=1..",
					     " [--prefill_fast_plan=0|1",
					     " [--prefill_order=0|1|2|3|4",
					     " --chunks_in_flight=1..",
					     " [--layout=",
					     " [serve: --session_slots=1.." };
	static char text[TEST_USAGE_BYTES];
	FILE *const written = tmpfile();
	const int saved = dup(STDERR_FILENO);
	const bool turned = written != NULL && saved >= 0 &&
			    dup2(fileno(written), STDERR_FILENO) ==
				    STDERR_FILENO;
	if (turned)
		wrong_usage();
	(void)fflush(stderr);
	bool passed = saved >= 0 &&
		      dup2(saved, STDERR_FILENO) == STDERR_FILENO &&
		      close(saved) == 0 && turned;
	size_t length = 0;
	if (written != NULL) {
		passed = fseek(written, 0L, SEEK_SET) == 0 && passed;
		length = fread(text, 1u, sizeof(text) - 1u, written);
		text[length] = '\0';
		(void)fclose(written);
	}
	int brackets = 0, parentheses = 0;
	for (size_t index = 0; index < length; index++) {
		brackets += text[index] == '[' ? 1 :
			    text[index] == ']' ? -1 :
						 0;
		parentheses += text[index] == '(' ? 1 :
			       text[index] == ')' ? -1 :
						    0;
	}
	passed = passed && length > sizeof(last) && brackets == 0 &&
		 parentheses == 0 &&
		 strncmp(text, first, sizeof(first) - 1u) == 0 &&
		 strcmp(text + length + 1u - sizeof(last), last) == 0;
	for (size_t index = 0; index < sizeof(named) / sizeof(named[0]);
	     index++)
		passed = passed && strstr(text, named[index]) != NULL;
	if (!passed)
		(void)fprintf(
			stderr,
			"FAILED: the usage: %zu bytes, %d brackets and %d parentheses open\n",
			length, brackets, parentheses);
	return passed;
}

int main(void)
{
	if (test_no_model()) /* make no_models: its one refusal, and the program's status */
		return test_no_model_refused() &&
				       test_no_model_program_refused() ?
			       0 :
			       1;
	static const struct refusal_case tests[] = {
		{ { NULL }, "refused: the command: none given\n", false, false },
		{ { "frobnicate", "tables", "pack.anemone" },
		  "refused: frobnicate: not a command\n",
		  false,
		  false },
		{ { "serve", "--no_such_option=1", "tables", "pack.anemone" },
		  "refused: --no_such_option=1: no such option",
		  false,
		  false },
		{ { "load", "--metrics=1", "pack.anemone" },
		  "refused: --metrics=1: not an option of this command\n",
		  false,
		  false },
		{ { "serve", "--seed=1", "--seed=2", "tables", "pack.anemone" },
		  "refused: --seed=2: given twice\n",
		  false,
		  false },
		{ { "serve", "--pair_max_users=1", "tables", "pack.anemone" },
		  "refused: --pair_max_users=1: takes a number 2 to 4\n",
		  false,
		  false },
		{ { "serve", "--pair_max_users=5", "tables", "pack.anemone" },
		  "refused: --pair_max_users=5: takes a number 2 to 4\n",
		  false,
		  false },
		{ { "serve", "--model_alias=a,,b", "tables", "pack.anemone" },
		  "refused: --model_alias: holds an empty name: single commas separate the names\n",
		  false,
		  false },
		{ { "serve", "--model_alias=a,b,a", "tables", "pack.anemone" },
		  "refused: --model_alias: holds a name twice\n",
		  false,
		  false },
		{ { "serve", "--port=0", "tables", "pack.anemone" },
		  "refused: --port=0: takes a number 1 to 65535\n",
		  false,
		  false },
		{ { "serve", "--card_order=1,1", "tables", "pack.anemone" },
		  "refused: --card_order=1,1: takes a list of distinct numbers, at most 16 values, each 0 to 15\n",
		  false,
		  false },
		{ { "serve", "--batch_rows=8,8,8,8,8,8,8,8,8,8,8", "tables",
		    "pack.anemone" },
		  "refused: --batch_rows=8,8,8,8,8,8,8,8,8,8,8: takes a list of numbers, at most 10 values, "
		  "each 1 to 64\n",
		  false,
		  false },
		{ { "serve", "--session_slots=max", "--session_slots=max",
		    "tables", "pack.anemone" },
		  "refused: --session_slots=max: given twice\n",
		  false,
		  false },
		{ { "serve", "--engram_ram_percent=auto",
		    "--engram_ram_percent=auto", "tables", "pack.anemone" },
		  "refused: --engram_ram_percent=auto: given twice\n",
		  false,
		  false },
		{ { "serve", "--bind_address=::1", "--bind_address=::1",
		    "tables", "pack.anemone" },
		  "refused: --bind_address=::1: a value, a command or a repeat this option refuses",
		  false,
		  false },
		{ { "serve", "--pipeline_order=newest", "tables",
		    "pack.anemone" },
		  "refused: --pipeline_order=newest: a value, a command or a repeat this option refuses",
		  false,
		  false },
		{ { "generate", "--pipeline_arrival=front",
		    "--pipeline_arrival=all", "messages", "tables",
		    "pack.anemone" },
		  "refused: --pipeline_arrival=all: a value, a command or a repeat this option refuses",
		  false,
		  false },
		{ { "load", "--pipeline_retire=mark", "pack.anemone" },
		  "refused: --pipeline_retire=mark: a value, a command or a repeat this option refuses",
		  false,
		  false },
		{ { "serve", "--batch_step_us=0,5", "tables", "pack.anemone" },
		  "refused: --batch_step_us=0,5: a single 0 turns the planning off",
		  false,
		  false },
		{ { "serve", "--draft=lookup", "--speculative=2", "tables",
		    "pack.anemone" },
		  "refused: --speculative: conflicts with the --draft given\n",
		  false,
		  false },
		{ { "generate", "--speculative=2", "--draft_block=5",
		    "--draft_positions=6", "messages", "tables",
		    "pack.anemone" },
		  "refused: --draft_positions: above --draft_block\n",
		  false,
		  false },
		{ { "serve", "--rows=6,8", "tables", "pack.anemone" },
		  "refused: --rows: the second count is the narrower program's: below the first\n",
		  false,
		  false },
		{ { "serve", "--speculative=2", "--rows=8",
		    "--pipeline_steps=2", "--draft_block=6",
		    "--draft_sampled_block=7", "tables", "pack.anemone" },
		  "refused: --draft_sampled_block: 0, or from the model's trained block to --draft_block\n",
		  false,
		  false },
		{ { "serve", "--placement=tp4_pro", "--speculative=2",
		    "--rows=8", "--pipeline_steps=2", "--draft_block=7",
		    "--draft_sampled_block=5", "tables", "pack.anemone" },
		  "refused: --draft_sampled_block: the pipelines': the TP splits cut the draft's "
		  "rows over their cards\n",
		  false,
		  false },
		{ { "serve", "--engram_ram_percent=auto",
		    "--engram_ram_percent=50", "tables", "pack.anemone" },
		  "refused: --engram_ram_percent: auto or a percent, not both\n",
		  false,
		  false },
		{ { "serve", "--session_slots=max", "--session_slots=2",
		    "tables", "pack.anemone" },
		  "refused: --session_slots: max or a count, not both\n",
		  false,
		  false },
		{ { "generate", "--ignore_eos=1", "--speculative=1", "messages",
		    "tables", "pack.anemone" },
		  "refused: --ignore_eos: non-speculative THIN only",
		  false,
		  false },
		{ { "serve", "--prefill_order=3", "tables", "pack.anemone" },
		  "refused: --prefill_order: concurrent prompt rows need",
		  false,
		  false },
		{ { "serve", "--engram_ram_percent=0", "--engram_hot_set=hot",
		    "tables", "pack.anemone" },
		  "refused: --engram_hot_set: taken only with its recorded --engram_hot_sha256",
		  false,
		  false },
		/* the first refusal table: its first row, a middle one and its last */
		{ { "serve", "--queue_depth=2", "--user_queue_depth=3",
		    "tables", "pack.anemone" },
		  "refused: --user_queue_depth: above --queue_depth\n",
		  false,
		  false },
		{ { "serve", "--live_stats_format=xml", "tables",
		    "pack.anemone" },
		  "refused: --live_stats_format: takes text, json or table\n",
		  false,
		  false },
		{ { "serve", "--tp_core_heads=3", "tables", "pack.anemone" },
		  "refused: --tp_core_heads: a multiple of the attention core's tile of heads\n",
		  false,
		  false },
		{ { "serve", "--batch_wide_head=1", "tables", "pack.anemone" },
		  "refused: --batch_draft_rows, --batch_wide_head, --batch_context_slabs, --batch_step_us and "
		  "--batch_verifiers: BATCH's own: give --batch_rows\n",
		  false,
		  false },
		{ { "serve", "--placement=tp2_pp2_pro", "tables",
		    "pack.anemone" },
		  "refused: --numerics: exact needs the reference CMP order",
		  false,
		  false },
		{ { "serve", "--placement=tp4_pro", "--layout=vision: card 0",
		    "tables", "pack.anemone" },
		  "refused: --layout: the pipeline splits' (PP5, PP5_A4NX, PP5_FITQ2, PP4_FITQ2) alone\n",
		  false,
		  false },
		/* the tensor table: its first row and its last */
		{ { "serve", "--placement=tp4_exl3", "--exl3_expert_parts=5",
		    "tables", "pack.exl3map" },
		  "refused: --exl3_expert_parts: 4 (the reference partition) or 8\n",
		  false,
		  false },
		{ { "serve", "--placement=tp4_exl3", "--tp_draft_layers=1",
		    "tables", "pack.exl3map" },
		  "refused: --tp_draft_layers: needs TP4_EXL3 with the BF16 wire",
		  false,
		  false },
		/* the draft's copy of embed.weight by codes: the PP splits' alone */
		{ { "serve", "--placement=tp4_pro",
		    "--draft_quantized_embedding=1", "tables", "pack.anemone" },
		  "refused: --draft_quantized_embedding: the pipelines': the TP splits' stages copy "
		  "embed.weight in bfloat16",
		  false,
		  false },
		/* PP5_A4NX's TC form: FP16 or I8X2 at its full intermediate, an INT8 form refused at the parse */
		{ { "serve", "--placement=pp5_a4nx", "--exl3_tc_form=2",
		    "tables", "pack.anemone" },
		  "refused: --exl3_tc_form: PP5_A4NX takes 0 (FP16) or 1 (I8X2)",
		  false,
		  false },
		{ { "serve", "--placement=pp5_a4nx", "--exl3_tc_form=3",
		    "tables", "pack.anemone" },
		  "refused: --exl3_tc_form: PP5_A4NX takes 0 (FP16) or 1 (I8X2)",
		  false,
		  false },
		{ { "serve", "--session_fork=1", "--cache_scope=1", "tables",
		    "pack.anemone" },
		  "refused: --session_fork: needs --cache_scope=0\n",
		  false,
		  false },
		{ { "serve", "--prefill_prefix_stable=1", "tables",
		    "pack.anemone" },
		  "refused: --prefill_prefix_stable: the TP4_EXL3 BF16 column-owner THIN recipe alone",
		  false,
		  false },
		{ { "serve", "--prefix_reuse_exact=1", "tables",
		    "pack.anemone" },
		  "refused: --prefix_reuse_exact: needs TP4_EXL3 column owners",
		  false,
		  false },
		{ { "generate", "--model_dir=folder" },
		  "refused: --model_dir: generate still takes MESSAGES",
		  false,
		  false },
		/* the file table: no pack, then one too many for the token ids */
		{ { "serve", "tables" },
		  "refused: the pack: none given (or --model_dir)\n",
		  false,
		  false },
		{ { "generate", "--prompt_token_ids=ids.json", "tables",
		    "first.anemone", "second.anemone" },
		  "refused: --prompt_token_ids: takes one pack\n",
		  false,
		  false },
		{ { "generate", "--draft_calibration=/nonexistent/calibration",
		    "messages", "tables", "pack.anemone" },
		  "refused: --draft_calibration: the file does not read",
		  false,
		  false },
		/* capture: the options it needs, what each case decides, what is out of its scope, its own values */
		{ { "capture", "--capture_golden=golden", "--capture_out=out",
		    "tables", "pack.anemone" },
		  "refused: capture: needs --capture_golden, --capture_cases and --capture_out\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--temperature=0.5", "tables",
		    "pack.anemone" },
		  "refused: --temperature: " CAPTURE_GREEDY,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--top_p=0.9", "tables", "pack.anemone" },
		  "refused: --top_p: " CAPTURE_GREEDY,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--generated_tokens=8", "tables",
		    "pack.anemone" },
		  "refused: --generated_tokens: each case's continuation decides\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--ignore_eos=1", "tables", "pack.anemone" },
		  "refused: --ignore_eos: a forced continuation ends at its limit alone\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--prompt_token_ids=ids.json", "tables",
		    "pack.anemone" },
		  "refused: --prompt_token_ids: each case's prompt_ids.json decides\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--reasoning_effort=1", "tables",
		    "pack.anemone" },
		  "refused: --reasoning_effort: each case's prompt decides\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--batch_rows=8", "tables", "pack.anemone" },
		  "refused: --batch_rows: BATCH heads are out of capture's scope\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--original_batch=1", "tables",
		    "pack.anemone" },
		  "refused: --original_batch=1: not an option of this command\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--original_head_offload=1", "tables",
		    "pack.anemone" },
		  "refused: --original_head_offload: the offloaded head is out of capture's scope\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--head_screen=1", "tables",
		    "pack.anemone" },
		  "refused: --head_screen: capture reads whole logits, which a screened step does not keep\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--dump_draft_ring=ring.bin", "tables",
		    "pack.anemone" },
		  "refused: --dump_draft_ring: a diagnostic, out of capture's scope\n",
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_rows=9", "tables",
		    "pack.anemone" },
		  "refused: --capture_rows=9" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_rows=0", "tables",
		    "pack.anemone" },
		  "refused: --capture_rows=0" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_rows=2", "--capture_rows=3",
		    "tables", "pack.anemone" },
		  "refused: --capture_rows=3" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_positions=0", "tables",
		    "pack.anemone" },
		  "refused: --capture_positions=0" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_free=2", "tables",
		    "pack.anemone" },
		  "refused: --capture_free=2" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_free=1", "--capture_free=1",
		    "tables", "pack.anemone" },
		  "refused: --capture_free=1" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_out=other", "tables",
		    "pack.anemone" },
		  "refused: --capture_out=other" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_store=bf16", "tables",
		    "pack.anemone" },
		  "refused: --capture_store=bf16" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_store=scores",
		    "--capture_store=topk64", "tables", "pack.anemone" },
		  "refused: --capture_store=topk64" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_reference=", "tables",
		    "pack.anemone" },
		  "refused: --capture_reference=" CAPTURE_VALUE,
		  false,
		  false },
		{ { CAPTURE_WORDS, "--capture_reference=a",
		    "--capture_reference=b", "tables", "pack.anemone" },
		  "refused: --capture_reference=b" CAPTURE_VALUE,
		  false,
		  false },
		{ { "generate", "--capture_store=scores", "messages", "tables",
		    "pack.anemone" },
		  "refused: --capture_store=scores: a value, a command or a repeat this option refuses",
		  false,
		  false },
		{ { "capture", "--capture_golden=", "--capture_cases=keys.txt",
		    "--capture_out=out", "tables", "pack.anemone" },
		  "refused: --capture_golden=" CAPTURE_VALUE,
		  false,
		  false },
		{ { "generate", "--capture_rows=2", "messages", "tables",
		    "pack.anemone" },
		  "refused: --capture_rows=2: a value, a command or a repeat this option refuses",
		  false,
		  false },
		/* a step of 1,024 rows reaches 4,096 image rows at most */
		{ { "serve", "--prefill_cone=1", "--wide_rows=1024",
		    "--image_session_rows=4095", "tables", "pack.anemone" },
		  "refused: --image_session_rows: 0, or from the rows a step's images can reach",
		  false,
		  false },
		{ { "serve", "--prefill_cone=1", "--wide_rows=1024",
		    "--image_session_rows=4096", "tables", "pack.anemone" },
		  "",
		  true,
		  false },
		/* the explicit BATCH on the TP4_EXL3 base: the inserted depth yields, an explicit one is refused */
		{ { EXL3_BATCH_SERVE, "tables", "pack.exl3map" },
		  YIELD_LINE,
		  true,
		  true },
		{ { EXL3_BATCH_SERVE, "--pipeline_steps=2", "tables",
		    "pack.exl3map" },
		  "refused: --batch_rows: BATCH runs on TP4_EXL3 (or with --original_batch=1) at "
		  "--pipeline_steps=1\n",
		  false,
		  true },
		/* the draft's layers on every card, an axis' or the user's, against the embedding on one */
		{ { TP4_SERVE, "--focus=decode", "--tp_replicated_embedding=0",
		    "tables", "pack.exl3map" },
		  EMBEDDING_REFUSED,
		  false,
		  true },
		{ { TP4_SERVE, "--concurrency=multiple",
		    "--tp_replicated_embedding=0", "tables", "pack.exl3map" },
		  EMBEDDING_REFUSED,
		  false,
		  true },
		{ { TP4_SERVE, "--tp_draft_layers=1",
		    "--tp_replicated_embedding=0", "tables", "pack.exl3map" },
		  EMBEDDING_REFUSED,
		  false,
		  true },
		{ { TP4_SERVE, "--concurrency=multiple",
		    "--tp_replicated_embedding=0", "--tp_draft_layers=0",
		    "tables", "pack.exl3map" },
		  "axes set --tp_draft_shards=1",
		  true,
		  true },
		/* a quarter of the index keys a card: 1 needs a program of eight rows, 2 goes without */
		{ { TP4_NARROW_SERVE, "--rows=6", "--tp_index_key_shares=1",
		    "tables", "pack.exl3map" },
		  "refused: --tp_index_key_shares: =1 needs ",
		  false,
		  false },
		{ { TP4_NARROW_SERVE, "--rows=8", "--tp_index_key_shares=1",
		    "tables", "pack.exl3map" },
		  "",
		  true,
		  false },
		{ { TP4_NARROW_SERVE, "--rows=6", "--tp_index_key_shares=2",
		    "tables", "pack.exl3map" },
		  "",
		  true,
		  false }
	};
	bool passed = true;
	for (size_t index = 0; index < sizeof(tests) / sizeof(tests[0]);
	     index++) {
		cases_run++;
		const pid_t child = fork();
		if (child == 0)
			_exit(child_case(&tests[index]) ? 0 : 1);
		int status = 0;
		const bool held = child > 0 &&
				  waitpid(child, &status, 0) == child &&
				  WIFEXITED(status) && WEXITSTATUS(status) == 0;
		if (!held)
			(void)fprintf(stderr,
				      "FAILED: parse refusal case %zu: %s\n",
				      index, tests[index].message);
		passed = held && passed;
	}
	passed = usage_whole() && passed;
	(void)printf("parse refusals: %s (%u cases)\n",
		     passed ? "PASS" : "FAIL", cases_run);
	return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
