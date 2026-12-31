/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_constraint.c: the constraint of a request's answer (server_internal.h's struct server_constraint), made from
 * the schema or the tools the request's body holds and kept until its command's final event.
 */
#include <stdlib.h>
#include <string.h>

#include "engine/runtime/constraint/json_constraint.h"
#include "server_internal.h"

#define CONSTRAINT_UNSUPPORTED                                                                  \
	"an answer held to a format or to its tools needs a server that "                       \
	"keeps each row's logits: --batch_wide_head=1 with --batch_rows (TP4_EXL3, TP4_FITQ), " \
	"or neither --batch_rows nor --original_batch=1; and no --original_head_offload=1"
#define CONSTRAINT_NO_REASONING_END                                            \
	"an answer held to a format or to its tools needs, beside reasoning, " \
	"a model whose reasoning ends with one token"

static bool answer_token_bytes(const void *context, uint32_t token_id,
			       const char **bytes_out, uint32_t *byte_count_out)
{
	const struct server_constraint *const own = context;
	return tokenizer_token_bytes(own->tokenizer, token_id, bytes_out,
				     byte_count_out) == STATUS_OK &&
	       (!tokenizer_token_is_added(own->tokenizer, token_id) ||
		(own->marker != NULL &&
		 strlen(own->marker) == *byte_count_out &&
		 memcmp(own->marker, *bytes_out, *byte_count_out) == 0));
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

bool server_constraint_refused(const struct http_server *server,
			       const struct chat_request *request,
			       struct chat_refusal *refusal)
{
	const bool has_logits = server->description.row_logits != NULL;
	if ((!request->answers_json && !request->holds_calls) ||
	    (has_logits && (request->reasoning_effort == 0 ||
			    server->reasoning_end_token <
				    server->description.vocabulary_size)))
		return false;
	refusal->status = HTTP_BAD_REQUEST;
	refusal->message = has_logits ? CONSTRAINT_NO_REASONING_END :
					CONSTRAINT_UNSUPPORTED;
	return true;
}

struct server_constraint *
server_constraint_create(const struct http_server *server,
			 const struct chat_request *request, const char *body,
			 struct chat_refusal *refusal)
{
	const bool is_reasoning = request->reasoning_effort != 0;
	if (server_constraint_refused(server, request, refusal))
		return NULL;
	struct server_constraint *const own =
		FAULT_POINT(server_memory) ? NULL : calloc(1, sizeof(*own));
	struct json_constraint_refusal reason;
	/* the request's reading took the same schema or tools: only memory can be short now */
	result_status status = STATUS_OUT_OF_MEMORY;
	if (own != NULL && request->holds_calls) {
		struct json_calls calls;
		chat_calls_held(request, body, &calls);
		own->marker = calls.markup->marker;
		status = json_constraint_create_calls(&calls, &own->schema,
						      &reason);
	} else if (own != NULL) {
		status = json_constraint_create(
			request->fit_count != 0 ? body + request->fit_begin :
						  NULL,
			request->fit_count, &own->schema, &reason);
	}
	if (status == STATUS_OK) {
		own->tokenizer = server->tokenizer;
		own->vocabulary = (struct constrained_vocabulary){
			.token_bytes = answer_token_bytes,
			.context = own,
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
