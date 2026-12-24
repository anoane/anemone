#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# card_test_run.sh FILE COMMAND...: one run of a card test for `make card_tests` (COMMAND may begin with NAME=value words).
# Its exit code is the test's, but 77 (tests/support/compared_nothing.h: it was given nothing to compare) is no failure:
# a line "passed COMMAND" or "compared nothing COMMAND" goes to FILE.
# card_test_run.sh FILE: the count of both, and the names of those that compared nothing; no run at all is a failure.
file=$1
shift
if [ $# -eq 0 ]; then
	passed=$(grep -c '^passed ' "$file")
	nothing=$(grep -c '^compared nothing ' "$file")
	echo "card_tests: $passed runs passed, $nothing compared nothing"
	sed -n 's/^compared nothing /  compared nothing: /p' "$file" | sort | uniq -c
	[ "$passed" -gt 0 ]
	exit
fi
env "$@"
code=$?
case $code in
0) echo "passed $*" >> "$file" ;;
77) echo "compared nothing $*" >> "$file" ;;
*) exit $code ;;
esac
