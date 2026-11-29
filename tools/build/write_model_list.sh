#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# write_model_list.sh OUT [FOLDER:PREFIX | format=SYMBOL | pretokenizer=SYMBOL]...: the build's model list
# (models/model_registry.h), prompt format list (models/model_prompt.h) and pre-tokenizer list
# (engine/input/tokenizer/tokenizer.h), written as kernel_images.c is (the Makefile's MODELS, each folder's prefix,
# PROMPT_FORMATS and PRETOKENIZERS from its module.mk): one entry, <prefix>_model_entry, per model folder in MODELS'
# order, the first the default, and each format's and pre-tokenizer's object in that order. No folder, no format or no
# pre-tokenizer: an empty list that still links (its count 0).
set -eu
out=$1
shift
# list TYPE NAME COUNT SYMBOL...: the extern declarations, the list NAME of SYMBOL... (one NULL when there is none)
# and its COUNT
list() {
	type=$1 name=$2 count=$3
	shift 3
	for symbol; do
		echo "extern const struct $type $symbol;"
	done
	if [ $# -eq 0 ]; then
		echo "const struct $type *const $name[1] = { NULL };"
		echo "const uint32_t $count = 0;"
	else
		printf 'const struct %s *const %s[] = {' "$type" "$name"
		separator=' '
		for symbol; do
			printf '%s&%s' "$separator" "$symbol"
			separator=', '
		done
		echo ' };'
		echo "const uint32_t $count = sizeof($name) / sizeof($name[0]);"
	fi
}
entries= formats= pretokenizers=
for argument; do
	case $argument in
	format=*) formats="$formats ${argument#format=}" ;;
	pretokenizer=*) pretokenizers="$pretokenizers ${argument#pretokenizer=}" ;;
	*) entries="$entries ${argument#*:}_model_entry" ;;
	esac
done
{
	echo "/* Written by tools/build/write_model_list.sh from the Makefile's MODELS: do not edit. */"
	echo '#include "models/model_registry.h"'
	echo
	list model_entry model_list model_list_count $entries
	list model_prompt_format model_prompt_format_list model_prompt_format_count $formats
	list pretokenizer pretokenizer_list pretokenizer_count $pretokenizers
} > "$out.tmp"
mv "$out.tmp" "$out"
