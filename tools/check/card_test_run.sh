#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# card_test_run.sh FILE COMMAND...: one run of a card test for `make card_tests` (COMMAND may begin with NAME=value words).
# A line "passed COMMAND", "compared nothing COMMAND" (exit code 77, tests/support/compared_nothing.h: it was given
# nothing to compare) or "failed CODE COMMAND" goes to FILE, and the runs go on: one broken test hides no other.
# card_test_run.sh FILE: the count of the three, the names of those that compared nothing and of those that failed. No
# run at all, or one that failed, is a failure.
file=$1
shift
if [ $# -eq 0 ]; then
	passed=$(grep -c '^passed ' "$file")
	nothing=$(grep -c '^compared nothing ' "$file")
	failed=$(grep -c '^failed ' "$file")
	echo "card_tests: $passed runs passed, $nothing compared nothing, $failed failed"
	sed -n 's/^compared nothing /  compared nothing: /p' "$file" | sort | uniq -c
	sed -n 's/^failed \([0-9]*\) \(.*\)/  FAILED (exit \1): \2/p' "$file"
	[ "$passed" -gt 0 ] && [ "$failed" -eq 0 ]
	exit
fi
env "$@"
code=$?
case $code in
0) echo "passed $*" >> "$file" ;;
77) echo "compared nothing $*" >> "$file" ;;
*) echo "failed $code $*" >> "$file" ;;
esac
