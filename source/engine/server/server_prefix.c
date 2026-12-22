/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * server_prefix.c: a beginning several prompts share is computed once (server_internal.h's server_prefix_waits and
 * server_prefix_started). It runs as a command of its own, without an answer, and the session store saves it
 * (server_sessions.c): the prompt that ran it goes on in its slot, the others load it. Prompts are compared by their
 * tokens within one cache namespace (--cache_scope), so no user learns from its own times or counts what another sent;
 * nothing is guessed from their text.
 */
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "common/hooks.h"
#include "server_internal.h"
#include "server_sessions.h"

#define OK STATUS_OK
/* the prompts counted as sharing a beginning: more say nothing new */
#define SHARING_MOST 256u

/* A prompt that waits or runs, or a session's tokens, the server knows; borrowed. */
struct known_prompt {
	const uint32_t *token_ids;
	uint32_t token_count;
	const struct cache_namespace *cache_namespace;
	const uint8_t *image_identity;
};

struct sharing {
	uint32_t count, tokens[SHARING_MOST];
};

static bool same_owner(const struct connection *connection,
		       const struct known_prompt *known)
{
	return server_cache_namespace_equal(known->cache_namespace,
					    &connection->cache_namespace) &&
	       memcmp(known->image_identity, connection->image_identity,
		      sizeof(connection->image_identity)) == 0;
}

/* The tokens both begin with, as far as the prompt's cold run and that of one of other_tokens have the same steps
 * (engine_shared_front): computed once there, their rows are those each would have computed itself. */
static void sharing_add(const struct http_server *server,
			const struct connection *connection, uint32_t least,
			const struct known_prompt *known, uint32_t other_tokens,
			struct sharing *sharing)
{
	if (known->token_ids == NULL || known->token_count < least ||
	    sharing->count == SHARING_MOST || !same_owner(connection, known))
		return;
	const uint32_t most = known->token_count < connection->token_count ?
				      known->token_count :
				      connection->token_count;
	uint32_t common = 0;
	while (common < most &&
	       known->token_ids[common] == connection->token_ids[common])
		common++;
	const uint32_t shared =
		common < least ? 0 :
				 engine_shared_front(server->engine,
						     connection->token_count,
						     other_tokens, common);
	if (shared >= least)
		sharing->tokens[sharing->count++] = shared;
}

/* Where the prompt's beginning is cut: the place that spares most, its tokens beyond the kept ones times the prompts
 * that share them; 0 where none shares least tokens. A waiting prompt is to load the beginning, so its own steps count
 * too; what runs or has ended only shows that the beginning comes again. */
static uint32_t shared_boundary(const struct http_server *server,
				const struct connection *connection,
				uint32_t kept, uint32_t least)
{
	struct sharing sharing = { 0 };
	const uint32_t own = connection->token_count;
	for (uint32_t place = 0; place < server->waiting_count; place++) {
		const struct connection *const other =
			&server->connections[server->waiting[place]];
		const struct known_prompt known = { other->token_ids,
						    other->token_count,
						    &other->cache_namespace,
						    other->image_identity };
		if (other != connection)
			sharing_add(server, connection, least, &known,
				    other->token_count, &sharing);
	}
	for (uint32_t slot = 0; slot < server->description.session_slot_count;
	     slot++) {
		const struct active_command *const active =
			&server->active[slot];
		const struct slot_history *const history =
			&server->slot_histories[slot];
		const bool is_running = active->token_ids != NULL;
		/* a session command's owner is its own (a load's is its snapshot's); the slot's history changes at
		 * its end */
		const bool is_session = is_running && active->operation != 0;
		const struct known_prompt known = {
			is_running ?
				active->token_ids :
				server->histories +
					(size_t)slot *
						server->description
							.context_token_limit,
			is_running ? active->prompt_token_count :
				     history->processed_count,
			is_session ? &active->cache_namespace :
				     &history->cache_namespace,
			is_running ? active->image_identity :
				     history->image_identity
		};
		sharing_add(server, connection, least, &known, own, &sharing);
	}
	for (uint32_t index = 0; index < server->store->snapshot_count;
	     index++) {
		const struct snapshot *const snapshot =
			&server->store->snapshots[index];
		const struct known_prompt known = { snapshot->token_ids,
						    snapshot->token_count,
						    &snapshot->cache_namespace,
						    snapshot->image_identity };
		sharing_add(server, connection, least, &known, own, &sharing);
	}
	uint64_t most = 0;
	uint32_t boundary = 0;
	for (uint32_t index = 0; index < sharing.count; index++) {
		uint32_t sharers = 0;
		for (uint32_t other = 0; other < sharing.count; other++)
			sharers += sharing.tokens[other] >=
						   sharing.tokens[index] ?
					   1u :
					   0u;
		const uint64_t spared =
			(uint64_t)(sharing.tokens[index] - kept) * sharers;
		boundary = spared > most ? sharing.tokens[index] : boundary;
		most = spared > most ? spared : most;
	}
	return boundary;
}

/* Whether a beginning of the prompt, at least least tokens, is being computed or saved now that its own cold run has
 * the steps of. */
static bool beginning_is_coming(const struct http_server *server,
				const struct connection *connection,
				uint32_t least)
{
	for (uint32_t slot = 0; slot < server->description.session_slot_count;
	     slot++) {
		const struct active_command *const active =
			&server->active[slot];
		const struct known_prompt known = { active->token_ids,
						    active->prompt_token_count,
						    &active->cache_namespace,
						    active->image_identity };
		/* another slot's beginning may be the one its cold run has the steps of (share2p, 21 Dec 2026) */
		if (active->token_ids != NULL && active->is_shared_prefix &&
		    known.token_count >= least &&
		    known.token_count < connection->token_count &&
		    same_owner(connection, &known) &&
		    memcmp(known.token_ids, connection->token_ids,
			   (size_t)known.token_count * sizeof(uint32_t)) == 0 &&
		    engine_shared_front(server->engine, connection->token_count,
					active->whole_prompt_count,
					known.token_count) == known.token_count)
			return true;
	}
	return false;
}

/* The beginning's command on session_slot, from its first token on: the few the slot may have kept ran in another
 * prompt's steps. */
static bool beginning_started(struct http_server *server, uint32_t session_slot,
			      struct connection *connection, uint32_t boundary)
{
	const size_t bytes = (size_t)boundary * sizeof(uint32_t);
	uint32_t *const token_ids = FAULT_POINT(server_memory) ? NULL :
								 malloc(bytes);
	if (token_ids == NULL)
		return false;
	memcpy(token_ids, connection->token_ids, bytes);
	const struct generation_command_record command = {
		.new_token_ids = token_ids,
		.session_slot = session_slot,
		.new_token_count = boundary,
		.whole_prompt_count = connection->token_count,
		.sampler_top_p = 1.0f,
		.request_tag = server_next_tag(server)
	};
	const result_status status = engine_submit(server->engine, &command);
	if (status != OK) {
		LOG_WARNING_ENTRY("server: a shared beginning does not run: %s",
				  status_text(status));
		free(token_ids);
		return false;
	}
	server->active[session_slot] = (struct active_command){
		.connection = NO_CONNECTION,
		.token_ids = token_ids,
		.request_tag = command.request_tag,
		.prompt_token_count = boundary,
		.whole_prompt_count = connection->token_count,
		.operation = SERVER_SHARED_PREFIX,
		.descriptor = -1,
		.is_shared_prefix = true,
		.cache_namespace = connection->cache_namespace
	};
	memcpy(server->histories +
		       (size_t)session_slot *
			       server->description.context_token_limit,
	       token_ids, bytes);
	struct slot_history *const history =
		&server->slot_histories[session_slot];
	*history =
		(struct slot_history){ .last_used = ++server->commands_started,
				       .cache_namespace =
					       connection->cache_namespace };
	memcpy(server->live.sessions[session_slot].user, connection->live.user,
	       sizeof(server->live.sessions[session_slot].user));
	return true;
}

/* The least tokens of a beginning the request may share beyond its kept ones, never under --prefix_reuse_tokens (a
 * shorter one is read again with the prompt); 0: none (no store or knob, another prefix policy, images, a request that
 * tried once, or a slot that keeps shared_prefix_tokens or leaves no more to read). */
static uint32_t prefix_least(const struct http_server *server,
			     const struct connection *connection, uint32_t kept)
{
	const uint32_t least = kept + server->shared_prefix_tokens;
	if (server->store == NULL || server->shared_prefix_tokens == 0 ||
	    server->disable_prefix_reuse ||
	    server->exact_prefix_reuse != SERVER_PREFIX_LEGACY ||
	    server->description.prefill_prefix_stable != 0 ||
	    connection->images != NULL || connection->prefix_attempted ||
	    kept >= server->shared_prefix_tokens ||
	    connection->token_count - kept <= server->shared_prefix_tokens)
		return 0;
	return least > server->prefix_reuse_tokens ?
		       least :
		       server->prefix_reuse_tokens;
}

bool server_prefix_waits(struct http_server *server,
			 struct connection *connection, uint32_t kept)
{
	ASSERT(server_tables_present(server));
	const uint32_t least = prefix_least(server, connection, kept);
	if (least == 0 || !beginning_is_coming(server, connection, least))
		return false;
	server->live.shared_prefix_waits += connection->prefix_waited ? 0u : 1u;
	connection->prefix_waited = true;
	return true;
}

bool server_prefix_started(struct http_server *server, uint32_t session_slot,
			   struct connection *connection, uint32_t kept)
{
	ASSERT(server_tables_present(server));
	const uint32_t least = prefix_least(server, connection, kept);
	if (least == 0)
		return false;
	connection->prefix_attempted = true;
	const uint32_t boundary =
		shared_boundary(server, connection, kept, least);
	if (boundary == 0 ||
	    !beginning_started(server, session_slot, connection, boundary))
		return false;
	connection->prefix_computed_tokens = boundary;
	server->live.shared_prefixes++;
	LOG_INFORMATION("server: slot %" PRIu32 " computes %" PRIu32
			" tokens that other prompts share, once",
			session_slot, boundary);
	return true;
}

void server_prefix_final(struct http_server *server, uint32_t session_slot,
			 const struct generation_event *event)
{
	ASSERT(server_tables_present(server));
	struct active_command *const active = &server->active[session_slot];
	const uint32_t tag = active->request_tag,
		       whole = active->whole_prompt_count;
	const bool is_held =
		event->event_kind == GENERATION_EVENT_FINISHED_AT_LIMIT &&
		event->status == OK &&
		event->session_token_count == active->prompt_token_count;
	/* a command can fail alone (no host memory for a paused session's pages): events_taken's rule */
	server->engine_failed = server->engine_failed ||
				(event->event_kind == GENERATION_EVENT_FAILED &&
				 (event->status == STATUS_DEVICE_ERROR ||
				  event->status == STATUS_TIMED_OUT)) ||
				engine_failure(server->engine) != OK;
	free(active->token_ids);
	*active = (struct active_command){ .connection = NO_CONNECTION };
	const bool is_saving =
		is_held && !server->is_stopping &&
		server_session_prefix_saving(server, session_slot, whole);
	for (uint32_t place = 0; place < server->waiting_count; place++) {
		struct connection *const waiting =
			&server->connections[server->waiting[place]];
		if (waiting->waiting_snapshot_slot != session_slot ||
		    waiting->waiting_snapshot_tag != tag)
			continue;
		waiting->waiting_snapshot_tag = active->request_tag;
		waiting->waiting_snapshot_slot =
			is_saving ? session_slot :
			is_held	  ? WAITING_SNAPSHOT_READY + session_slot :
				    NO_WAITING_SNAPSHOT;
	}
}
