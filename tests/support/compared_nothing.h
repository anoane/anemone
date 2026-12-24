/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * compared_nothing.h: the exit code of a card test that was given nothing to compare, for example a replay of captures
 * without its folder. It neither passed nor failed: `make card_tests` goes on and names it at its end
 * (tools/check/card_test_run.sh, which knows the same number).
 */
#ifndef COMPARED_NOTHING_H
#define COMPARED_NOTHING_H

enum {
	TEST_COMPARED_NOTHING =
		77 /* what automake's tests exit with to be skipped */
};

#endif
