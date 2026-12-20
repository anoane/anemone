/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_constraint.c: the constraint of a request's JSON answer (server_internal.h's struct server_constraint), made
 * from the schema the request's body holds and kept until its command's final event.
 */
#include <stdlib.h>

#include "engine/runtime/constraint/json_constraint.h"
#include "server_internal.h"

#define CONSTRAINT_UNSUPPORTED \
	"a JSON response_format needs a server without --batch_rows, head program banks and a screened head"
#define CONSTRAINT_NO_REASONING_END \
	"a JSON response_format beside reasoning needs a model whose reasoning ends with one token"

static bool answer_token_bytes(const void *context, uint32_t token_id,
			       const char **bytes_out, uint32_t *byte_count_out)
{
	const struct text_tokenizer *const tokenizer = context;
	return !tokenizer_token_is_added(tokenizer, token_id) &&
	       tokenizer_token_bytes(tokenizer, token_id, bytes_out,
				     byte_count_out) == STATUS_OK;
}

void server_constraint_destroy(struct server_constraint *constraint)
{
	if (constraint == NULL)
		return;
	json_walk_destroy(constraint->answer.walk);
	json_walk_destroy(constraint->answer.next);
	json_constraint_destroy(constraint->schema);
	free(constraint);
}

struct server_constraint *
server_constraint_create(const struct http_server *server,
			 const struct chat_request *request, const char *body,
			 struct chat_refusal *refusal)
{
	const bool is_reasoning = request->reasoning_effort != 0;
	if (server->description.row_logits == NULL ||
	    (is_reasoning && server->reasoning_end_token >=
				     server->description.vocabulary_size)) {
		refusal->status = HTTP_BAD_REQUEST;
		refusal->message = server->description.row_logits == NULL ?
					   CONSTRAINT_UNSUPPORTED :
					   CONSTRAINT_NO_REASONING_END;
		return NULL;
	}
	struct server_constraint *const own =
		FAULT_POINT(server_memory) ? NULL : calloc(1, sizeof(*own));
	struct json_constraint_refusal reason;
	/* the request's reading took the same schema: only memory can be short now */
	result_status status =
		own == NULL ?
			STATUS_OUT_OF_MEMORY :
			json_constraint_create(
				request->schema_count != 0 ?
					body + request->schema_begin :
					NULL,
				request->schema_count, &own->schema, &reason);
	if (status == STATUS_OK) {
		own->vocabulary = (struct constrained_vocabulary){
			.token_bytes = answer_token_bytes,
			.context = server->tokenizer,
			.end_token_id = server->description.end_token_id
		};
		own->answer = (struct answer_constraint){
			.vocabulary = &own->vocabulary,
			.walk = json_walk_create(own->schema),
			.next = json_walk_create(own->schema),
			.reasoning_end_token = server->reasoning_end_token,
			.is_reasoning = is_reasoning
		};
		status = own->answer.walk == NULL || own->answer.next == NULL ?
				 STATUS_OUT_OF_MEMORY :
				 STATUS_OK;
	}
	if (status == STATUS_OK)
		return own;
	server_constraint_destroy(own);
	refusal->status = HTTP_SERVER_ERROR;
	return NULL;
}
