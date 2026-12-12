/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Optional HTTP transport. Neither shell parsing nor a proxy, client configuration, inherited
 * credentials or automatic redirect handling belongs in an image request. Resolve one hop, check
 * the numeric destination and pin the connection while retaining the original TLS name. */
#include "image_fetch.h"
#include "common/hooks.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#define URL_LIMIT 8192u
#define HOST_LIMIT 253u
#define PORT_LIMIT 65535u
#define DECIMAL 10u
#define REDIRECT_LIMIT 3u
#define DOWNLOAD_SECONDS 8
#define MS_PER_SECOND 1000
#define NS_PER_MS 1000000L
#define CONNECT_OVERHEAD 6u
#define RULE_BYTES (INET6_ADDRSTRLEN + CONNECT_OVERHEAD)
#define ADDRESS_LIMIT 8u
#define CURL_CONNECT_FAILED 7
#define STATUS_DIGITS 3u
#define REPORT_OVERHEAD (STATUS_DIGITS + 2u)
#define OUTPUT_LIMIT (IMAGE_MAX_BYTES + URL_LIMIT + REPORT_OVERHEAD)
#define ADDRESS_OUTPUT_LIMIT 16384u
#define SOCKET_ENDS 2u
#define FIRST_OTHER_FD 3
#define URL_SETTING "url = \""
#define END_SETTING "\"\n"
#define ASCII_DELETE 127u
#define IPV6_GLOBAL_MASK 0xe0u
#define IPV6_GLOBAL 0x20u
#define ADDRESS_WORD 2u
#define IPV6_EMBEDDED_V4 12u

static bool parse_url(const char *url, size_t count, char host[HOST_LIMIT + 1u])
{
	if (!url || count == 0 || count > URL_LIMIT)
		return false;
	for (size_t index = 0; index < count; index++) {
		unsigned char byte = (unsigned char)url[index];
		if (byte <= ' ' || byte >= ASCII_DELETE || byte == '"' ||
		    byte == '\\')
			return false;
	}
	size_t begin = 0;
	if (count > strlen("https://") &&
	    strncasecmp(url, "https://", strlen("https://")) == 0)
		begin = strlen("https://");
	else if (count > strlen("http://") &&
		 strncasecmp(url, "http://", strlen("http://")) == 0)
		begin = strlen("http://");
	else
		return false;
	size_t end = begin;
	while (end < count && url[end] != '/' && url[end] != '?' &&
	       url[end] != '#')
		end++;
	size_t cursor = begin;
	const bool literal = url[begin] == '[';
	if (literal) {
		begin++;
		cursor = begin;
		while (cursor < end && url[cursor] != ']')
			cursor++;
		if (cursor == end)
			return false;
	} else {
		while (cursor < end && url[cursor] != ':') {
			const char letter = url[cursor++];
			if (!((letter >= '0' && letter <= '9') ||
			      (letter >= 'a' && letter <= 'z') ||
			      (letter >= 'A' && letter <= 'Z') ||
			      letter == '.' || letter == '-'))
				return false;
		}
	}
	if (cursor == begin || cursor - begin > HOST_LIMIT || url[begin] == '-')
		return false;
	memcpy(host, url + begin, cursor - begin);
	host[cursor - begin] = '\0';
	if (literal) {
		struct in6_addr address;
		if (inet_pton(AF_INET6, host, &address) != 1)
			return false;
		cursor++;
	}
	if (cursor == end)
		return true;
	if (url[cursor++] != ':')
		return false;
	uint32_t port = 0;
	for (; cursor < end; cursor++) {
		if (url[cursor] < '0' || url[cursor] > '9')
			return false;
		port = port * DECIMAL + (uint32_t)(url[cursor] - '0');
		if (port > PORT_LIMIT)
			return false;
	}
	return port != 0;
}

bool image_remote_url(const char *url, size_t count)
{
	char host[HOST_LIMIT + 1u];
	return parse_url(url, count, host);
}

static bool public_ipv4(const uint8_t *address)
{
	/* Non-public, shared, documentation and transition ranges, in network byte order. */
	enum {
		PREFIX_BYTES = 3,
		MULTICAST_BEGIN = 224,
		PRIVATE_BEGIN = 16,
		PRIVATE_END = 31,
		SHARED_BEGIN = 64,
		SHARED_END = 127,
		PRIVATE_NET = 172,
		SHARED_NET = 100
	};
	static const uint8_t reserved[] = { 0, 10, 127 };
	static const uint8_t networks[][ADDRESS_WORD] = {
		{ 169, 254 }, { 192, 168 }, { 198, 18 }, { 198, 19 }
	};
	static const uint8_t blocks[][PREFIX_BYTES] = { { 192, 0, 0 },
							{ 192, 0, 2 },
							{ 192, 88, 99 },
							{ 198, 51, 100 },
							{ 203, 0, 113 } };
	if (address[0] >= MULTICAST_BEGIN ||
	    memchr(reserved, address[0], sizeof(reserved)) != NULL ||
	    (address[0] == PRIVATE_NET && address[1] >= PRIVATE_BEGIN &&
	     address[1] <= PRIVATE_END) ||
	    (address[0] == SHARED_NET && address[1] >= SHARED_BEGIN &&
	     address[1] <= SHARED_END))
		return false;
	for (size_t index = 0; index < sizeof(networks) / sizeof(networks[0]);
	     index++)
		if (memcmp(address, networks[index], ADDRESS_WORD) == 0)
			return false;
	for (size_t index = 0; index < sizeof(blocks) / sizeof(blocks[0]);
	     index++)
		if (memcmp(address, blocks[index], PREFIX_BYTES) == 0)
			return false;
	return true;
}

static bool public_ipv6(const struct in6_addr *address)
{
	const uint8_t *bytes = address->s6_addr;
	if (IN6_IS_ADDR_V4MAPPED(address))
		return public_ipv4(bytes + IPV6_EMBEDDED_V4);
	/* Only global unicast. Exclude 6to4 (2002::/16), the IETF protocol assignments (2001::/23) and both
	 * documentation prefixes (2001:db8::/32, 3fff::/20). */
	static const uint8_t tunnel[] = { 0x20, 0x02 };
	static const uint8_t special[] = { 0x20, 0x01 };
	static const uint8_t documentation[] = { 0x20, 0x01, 0x0d, 0xb8 };
	static const uint8_t wide_documentation[] = { 0x3f, 0xff };
	enum { SPECIAL_END = 0x02, WIDE_DOCUMENTATION_NIBBLE = 0xf0 };
	return (bytes[0] & IPV6_GLOBAL_MASK) == IPV6_GLOBAL &&
	       memcmp(bytes, tunnel, sizeof(tunnel)) != 0 &&
	       (memcmp(bytes, special, sizeof(special)) != 0 ||
		bytes[ADDRESS_WORD] >= SPECIAL_END) &&
	       memcmp(bytes, documentation, sizeof(documentation)) != 0 &&
	       (memcmp(bytes, wide_documentation, sizeof(wide_documentation)) !=
			0 ||
		(bytes[ADDRESS_WORD] & WIDE_DOCUMENTATION_NIBBLE) != 0);
}

static int remaining_ms(struct timespec deadline)
{
	struct timespec now;
	if (clock_gettime(CLOCK_MONOTONIC, &now) != 0 ||
	    deadline.tv_sec < now.tv_sec)
		return 0;
	const long seconds = deadline.tv_sec - now.tv_sec;
	if (seconds > DOWNLOAD_SECONDS)
		return 0;
	const long left = seconds * MS_PER_SECOND +
			  (deadline.tv_nsec - now.tv_nsec) / NS_PER_MS;
	return left > 0 ? (int)left : 0;
}

/* Linux helpers inherit only the socket on stdin/stdout and /dev/null on stderr.
 * One absolute deadline includes name service, the transfer, all hops and child exit. */
static MUST_CHECK result_status run_helper(char *const arguments[],
					   const char *input, uint8_t *output,
					   size_t capacity, size_t *written_out,
					   int *exit_code_out,
					   struct timespec deadline)
{
	int pair[SOCKET_ENDS];
	if (remaining_ms(deadline) == 0)
		return STATUS_TIMED_OUT;
	if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) != 0)
		return STATUS_INPUT_OUTPUT_ERROR;
	posix_spawn_file_actions_t actions;
	const bool ready = posix_spawn_file_actions_init(&actions) == 0;
	pid_t child = 0;
	char *const environment[] = { NULL };
	bool started = false;
	if (ready && pair[1] >= FIRST_OTHER_FD) {
		int error = posix_spawn_file_actions_adddup2(&actions, pair[1],
							     STDIN_FILENO);
		if (!error)
			error = posix_spawn_file_actions_adddup2(
				&actions, pair[1], STDOUT_FILENO);
		if (!error)
			error = posix_spawn_file_actions_addopen(&actions,
								 STDERR_FILENO,
								 "/dev/null",
								 O_WRONLY, 0);
		if (!error)
			error = posix_spawn_file_actions_addclosefrom_np(
				&actions, FIRST_OTHER_FD);
		if (!error)
			started = posix_spawn(&child, arguments[0], &actions,
					      NULL, arguments,
					      environment) == 0;
	}
	if (ready)
		(void)posix_spawn_file_actions_destroy(&actions);
	(void)close(pair[1]);
	result_status status = STATUS_INPUT_OUTPUT_ERROR;
	size_t written = 0;
	const size_t length = strlen(input);
	size_t sent = 0;
	while (started && sent < length && remaining_ms(deadline) > 0) {
		const ssize_t count = send(pair[0], input + sent, length - sent,
					   MSG_NOSIGNAL | MSG_DONTWAIT);
		if (count < 0 && errno == EINTR)
			continue;
		if (count <= 0)
			break;
		sent += (size_t)count;
	}
	const int finished = shutdown(pair[0], SHUT_WR);
	if (started && sent == length && finished == 0) {
		struct pollfd event = { .fd = pair[0], .events = POLLIN };
		while (written < capacity) {
			int left = remaining_ms(deadline);
			if (left == 0) {
				status = STATUS_TIMED_OUT;
				break;
			}
			const int polled = poll(&event, 1, left);
			if (polled < 0 && errno == EINTR)
				continue;
			if (polled <= 0) {
				if (polled == 0)
					status = STATUS_TIMED_OUT;
				break;
			}
			const ssize_t count = recv(pair[0], output + written,
						   capacity - written,
						   MSG_DONTWAIT);
			if (count < 0 && (errno == EINTR || errno == EAGAIN))
				continue;
			if (count <= 0) {
				if (count == 0)
					status = STATUS_OK;
				break;
			}
			written += (size_t)count;
		}
	}
	(void)close(pair[0]);
	if (!started)
		return STATUS_INPUT_OUTPUT_ERROR;
	int code = 0;
	while (status == STATUS_OK) {
		pid_t waited = waitpid(child, &code, WNOHANG);
		if (waited == child) {
			if (!WIFEXITED(code))
				return STATUS_INPUT_OUTPUT_ERROR;
			*exit_code_out = WEXITSTATUS(code);
			*written_out = written;
			return STATUS_OK;
		}
		if (waited < 0 && errno != EINTR)
			return STATUS_INPUT_OUTPUT_ERROR;
		if (remaining_ms(deadline) == 0)
			status = STATUS_TIMED_OUT;
		else
			(void)poll(NULL, 0, 1);
	}
	(void)kill(child, SIGKILL);
	while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {
	}
	return status;
}

struct destinations {
	char rules[ADDRESS_LIMIT][RULE_BYTES];
	uint32_t count;
};

bool image_fetch_public(const char *numeric)
{
	struct in_addr ipv4;
	struct in6_addr ipv6;
	if (numeric != NULL && inet_pton(AF_INET6, numeric, &ipv6) == 1)
		return public_ipv6(&ipv6);
	return numeric != NULL && inet_pton(AF_INET, numeric, &ipv4) == 1 &&
	       public_ipv4((const uint8_t *)&ipv4);
}

static MUST_CHECK result_status add_destination(struct destinations *list,
						const char *numeric,
						bool allow_private)
{
	struct in_addr ipv4;
	struct in6_addr ipv6;
	const bool extended = inet_pton(AF_INET6, numeric, &ipv6) == 1;
	if (!extended && inet_pton(AF_INET, numeric, &ipv4) != 1)
		return STATUS_INPUT_OUTPUT_ERROR;
	if (!allow_private && !image_fetch_public(numeric))
		return STATUS_UNSUPPORTED;
	/* Empty match host and port pin even alternate URL spellings to this address. */
	char rule[RULE_BYTES];
	const int length = snprintf(rule, sizeof(rule),
				    extended ? "::[%s]:" : "::%s:", numeric);
	if (length <= 0 || (size_t)length >= sizeof(rule))
		return STATUS_INVALID_ARGUMENT;
	for (uint32_t index = 0; index < list->count; index++)
		if (strcmp(rule, list->rules[index]) == 0)
			return STATUS_OK;
	if (list->count < ADDRESS_LIMIT)
		memcpy(list->rules[list->count++], rule, (size_t)length + 1u);
	return STATUS_OK;
}

static MUST_CHECK result_status destinations_for(char *host, bool allow_private,
						 struct timespec deadline,
						 struct destinations *list)
{
	struct in_addr ipv4;
	struct in6_addr ipv6;
	if (inet_pton(AF_INET, host, &ipv4) == 1 ||
	    inet_pton(AF_INET6, host, &ipv6) == 1)
		return add_destination(list, host, allow_private);
	char program[] = "/usr/bin/getent", database[] = "ahosts";
	char *const args[] = { program, database, host, NULL };
	char answer[ADDRESS_OUTPUT_LIMIT + 1u];
	size_t count = 0;
	int code = 0;
	result_status status = run_helper(args, "", (uint8_t *)answer,
					  ADDRESS_OUTPUT_LIMIT, &count, &code,
					  deadline);
	if (status != STATUS_OK)
		return status;
	if (code != 0)
		return STATUS_INPUT_OUTPUT_ERROR;
	answer[count] = '\0';
	char *state = NULL;
	for (char *line = strtok_r(answer, "\n", &state); line != NULL;
	     line = strtok_r(NULL, "\n", &state)) {
		line[strcspn(line, " \t\r")] = '\0';
		status = add_destination(list, line, allow_private);
		if (status != STATUS_OK)
			return status;
	}
	return list->count == 0 ? STATUS_INPUT_OUTPUT_ERROR : STATUS_OK;
}

static MUST_CHECK result_status fetch_hops(char *url, bool allow_private,
					   struct timespec deadline,
					   uint8_t *buffer, size_t *count_out)
{
	char program[] = "/usr/bin/curl", no_config[] = "-q", quiet[] = "-s",
	     glob[] = "-g", protocol[] = "--proto", schemes[] = "=http,https",
	     no_proxy[] = "--noproxy", all[] = "*", connect[] = "--connect-to",
	     limit[] = "--max-filesize", report[] = "--write-out",
	     format[] = "\n%{redirect_url}\n%{http_code}",
	     config[] = "--config", stream[] = "-", rule[RULE_BYTES],
	     maximum[sizeof("4294967295")];
	const int digits =
		snprintf(maximum, sizeof(maximum), "%u", IMAGE_MAX_BYTES);
	if (digits <= 0 || (size_t)digits >= sizeof(maximum))
		return STATUS_INVALID_ARGUMENT;
	char *const args[] = { program, no_config, quiet,  glob,    protocol,
			       schemes, no_proxy,  all,	   connect, rule,
			       limit,	maximum,   report, format,  config,
			       stream,	NULL };
	for (uint32_t hop = 0; hop <= REDIRECT_LIMIT; hop++) {
		char host[HOST_LIMIT + 1u],
			request[sizeof(URL_SETTING) + URL_LIMIT +
				sizeof(END_SETTING)];
		if (!parse_url(url, strlen(url), host))
			return STATUS_INVALID_ARGUMENT;
		struct destinations list = { 0 };
		result_status status =
			destinations_for(host, allow_private, deadline, &list);
		if (status != STATUS_OK)
			return status;
		const int length = snprintf(request, sizeof(request),
					    URL_SETTING "%s" END_SETTING, url);
		if (length <= 0 || (size_t)length >= sizeof(request))
			return STATUS_INVALID_ARGUMENT;
		size_t count = 0;
		/* Retry only connection failure. No repeat after sending an HTTP request. */
		int exit_code = CURL_CONNECT_FAILED;
		for (uint32_t index = 0;
		     index < list.count && exit_code == CURL_CONNECT_FAILED;
		     index++) {
			memcpy(rule, list.rules[index], sizeof(rule));
			status = run_helper(args, request, buffer,
					    OUTPUT_LIMIT + 1u, &count,
					    &exit_code, deadline);
			if (status != STATUS_OK)
				return status;
		}
		if (exit_code != 0)
			return STATUS_INPUT_OUTPUT_ERROR;
		if (count < REPORT_OVERHEAD ||
		    buffer[count - STATUS_DIGITS - 1u] != '\n')
			return STATUS_INPUT_OUTPUT_ERROR;
		const uint8_t *code = buffer + count - STATUS_DIGITS;
		if (memcmp(code, "200", STATUS_DIGITS) == 0) {
			if (count <= REPORT_OVERHEAD ||
			    count - REPORT_OVERHEAD > IMAGE_MAX_BYTES ||
			    buffer[count - REPORT_OVERHEAD] != '\n')
				return STATUS_INPUT_OUTPUT_ERROR;
			*count_out = count - REPORT_OVERHEAD;
			return STATUS_OK;
		}
		if (code[0] != '3' || memcmp(code, "304", STATUS_DIGITS) == 0)
			return STATUS_INPUT_OUTPUT_ERROR;
		const uint8_t *separator =
			memrchr(buffer, '\n', count - STATUS_DIGITS - 1u);
		if (!separator ||
		    (size_t)(separator - buffer) > IMAGE_MAX_BYTES)
			return STATUS_INPUT_OUTPUT_ERROR;
		const size_t next =
			count - REPORT_OVERHEAD - (size_t)(separator - buffer);
		if (next == 0 || next > URL_LIMIT ||
		    memchr(separator + 1, '\0', next) != NULL)
			return STATUS_INPUT_OUTPUT_ERROR;
		memcpy(url, separator + 1, next);
		url[next] = '\0';
	}
	return STATUS_INPUT_OUTPUT_ERROR;
}

result_status image_fetch(const char *url, size_t count, bool allow_private,
			  struct timespec *deadline, uint8_t **bytes_out,
			  size_t *count_out)
{
	if (!deadline || !bytes_out || !count_out ||
	    !image_remote_url(url, count))
		return STATUS_INVALID_ARGUMENT;
	if (deadline->tv_sec == 0) {
		if (clock_gettime(CLOCK_MONOTONIC, deadline) != 0)
			return STATUS_INPUT_OUTPUT_ERROR;
		deadline->tv_sec += DOWNLOAD_SECONDS;
	}
	char current[URL_LIMIT + 1u];
	memcpy(current, url, count);
	current[count] = '\0';
	uint8_t *buffer = FAULT_POINT(chat_memory) ? NULL :
						     malloc(OUTPUT_LIMIT + 1u);
	if (buffer == NULL)
		return STATUS_OUT_OF_MEMORY;
	size_t written = 0;
	const result_status status =
		fetch_hops(current, allow_private, *deadline, buffer, &written);
	if (status != STATUS_OK) {
		free(buffer);
		return status;
	}
	uint8_t *const exact =
		FAULT_POINT(chat_memory) ? NULL : realloc(buffer, written);
	if (!exact) {
		free(buffer);
		return STATUS_OUT_OF_MEMORY;
	}
	*bytes_out = exact;
	*count_out = written;
	return STATUS_OK;
}
