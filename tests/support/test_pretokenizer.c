/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* test_pretokenizer.c: the tests' pre-tokenizer. Contract: test_pretokenizer.h. */
#include "test_pretokenizer.h"

static const char *tables_check(const uint8_t *class_blocks, size_t class_count)
{
	(void)class_blocks;
	(void)class_count;
	return NULL;
}

MUST_CHECK static result_status
segment_encode(struct tokenizer_encoder *encoder,
	       const struct tokenizer_segment *segment)
{
	size_t begin = segment->position;
	result_status status = STATUS_OK;
	for (size_t at = begin + 1u; status == STATUS_OK && at <= segment->end;
	     at++)
		if (at == segment->end || segment->text[at] == ' ') {
			status = tokenizer_piece_encode(encoder, begin, at);
			begin = at;
		}
	return status;
}

const struct pretokenizer test_pretokenizer = {
	.tables_kind = TEST_PRETOKENIZER_TABLES_KIND,
	.kind_classes = 0,
	.tables_check = tables_check,
	.segment_encode = segment_encode
};

result_status test_tokenizer_open(const void *tables, uint64_t table_byte_count,
				  struct text_tokenizer **tokenizer_out)
{
	static const struct pretokenizer *const kinds[] = { &test_pretokenizer };
	return tokenizer_open_pretokenizers(tables, table_byte_count, kinds,
					    sizeof(kinds) / sizeof(kinds[0]),
					    tokenizer_out);
}
