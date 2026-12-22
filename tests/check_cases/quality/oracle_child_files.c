/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Isolated private-helper regression (22 December 2026): the BATCH fit oracles' children are forked in turn, and each
 * closes the pipe ends of those before it, so the files it opens next take their numbers. The step that hands the
 * cards over runs in parent and child alike: a child must neither write into those files nor close them. Four
 * children, as a TP4_FITQ start's, take the parent's cards, hold files under the earlier numbers across that step
 * and answer; the parent reads each one's answer. */
#include "../../../source/engine/cli/cli_run.c"

#define TEST_FILES 8u /* more than the earlier children's pipe ends */
#define TEST_CARDS 4u
#define TEST_CARD_BYTES (UINT64_C(64) << 30u)
#define TEST_SESSIONS \
	5u /* the first child's answer; each next one's is one more */

/* A child from its fork to its answer: 0 where a check fails. */
static void child_run(uint32_t kind, int cards_in, int answer_out)
{
	const int earlier = oracles[ORACLE_WIDE].cards_fd;
	bool ok = oracle_child_begin(cards_in, answer_out);
	int files[TEST_FILES];
	bool reused = kind == ORACLE_WIDE; /* no child before the first */
	for (uint32_t index = 0; index < TEST_FILES; index++) {
		FILE *const file = tmpfile();
		files[index] = file != NULL ? fileno(file) : -1;
		reused = reused || files[index] == earlier;
	}
	ok = ok && reused && oracle_cards_read() == STATUS_OK &&
	     card_count == TEST_CARDS &&
	     descriptions[TEST_CARDS - 1u].memory_total_bytes ==
		     TEST_CARD_BYTES;
	oracle_cards_write();
	for (uint32_t index = 0; index < TEST_FILES; index++) {
		struct stat file;
		ok = ok && fstat(files[index], &file) == 0 && file.st_size == 0;
	}
	oracle_answer(ok ? TEST_SESSIONS + kind : 0u);
}

int main(void)
{
	int64_t held[ORACLES];
	bool passed = true;
	oracle_started = monotonic_seconds();
	for (uint32_t kind = 0; passed && kind < ORACLES; kind++) {
		int described[ORACLE_PIPE_ENDS], answer[ORACLE_PIPE_ENDS];
		passed = pipe2(described, O_CLOEXEC) == 0 &&
			 pipe2(answer, O_CLOEXEC) == 0;
		const pid_t child = passed ? fork() : -1;
		if (child == 0)
			child_run(kind, described[0], answer[1]);
		passed = child > 0 && close(described[0]) == 0 &&
			 close(answer[1]) == 0;
		if (passed)
			oracles[kind] = (struct batch_oracle){ child,
							       described[1],
							       answer[0] };
	}
	card_count = TEST_CARDS;
	for (uint32_t card = 0; card < TEST_CARDS; card++)
		descriptions[card].memory_total_bytes = TEST_CARD_BYTES;
	oracle_cards_write();
	oracle_answers_read(true, held);
	for (uint32_t kind = 0; kind < ORACLES; kind++) {
		const bool answered = held[kind] ==
				      (int64_t)(TEST_SESSIONS + kind);
		if (!answered)
			(void)fprintf(
				stderr,
				"FAILED: child %" PRIu32 " answered %" PRId64
				" (0: a file of its own was written or closed; -1: none)\n",
				kind, held[kind]);
		passed = passed && answered;
	}
	return passed ? 0 : 1;
}
