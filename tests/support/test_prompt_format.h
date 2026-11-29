/* SPDX-License-Identifier: AGPL-3.0-or-later */
/*
 * test_prompt_format.h: the prompt format the server's tests read, render and answer requests with, as the cli
 * passes the run's: the build's default model's checkpoint format (models/model_registry.h); and the tests'
 * synthetic format, which no model's checkpoint names but the tests' function model's. Test support: no part of
 * the engine.
 *
 * Contract of the synthetic format (TEST_SYNTHETIC_FORMAT_NAME):
 *   - Efforts 1 (low), TEST_SYNTHETIC_DEFAULT_EFFORT (medium, high, xhigh; the default) and MODEL_PROMPT_MOST_EFFORT
 *     (max); none and off are 0. Its end of reasoning is "</think>".
 *   - render_spans writes each message of the array messages_json as "<|" role "|>" and its content's unescaped
 *     bytes, a role one of system, user, assistant and tool and a content a string; then, with tools, "<|tools|>"
 *     and tools_json's bytes as given; then "<|assistant|>", and "<think>" when the options think, else "</think>"
 *     (the answer follows, as a reasoning template's thinking-off prompt ends). Each marker is a trusted span, every
 *     content byte outside them. Anything else (not an array, a message not an object of those, a prompt longer than
 *     prompt_capacity) is STATUS_INVALID_ARGUMENT, no memory STATUS_OUT_OF_MEMORY, the count and the spans
 *     untouched.
 *   - Its tool calls (calls): a block is TEST_SYNTHETIC_CALLS_BEGIN, then each call TEST_SYNTHETIC_CALL_BEGIN, its
 *     name (bytes with no '<', not empty), TEST_SYNTHETIC_CALL_ARGUMENTS, its arguments (a JSON object, given out as
 *     written) and TEST_SYNTHETIC_CALL_END, then TEST_SYNTHETIC_CALLS_END, with no byte between them. One reading is
 *     both the reference's rule and the tolerant one: a block opens at its beginning anywhere in the content, a call
 *     goes out once it is whole, the closing ends the block, and anything else waits for the end, where the bytes no
 *     whole call took go out as text (the whole block, by the server, when no call was whole). Names go out as
 *     written. Its repair kinds are the server's two, a stray head and a block given out as text; it counts none of
 *     its own.
 */
#ifndef TEST_PROMPT_FORMAT_H
#define TEST_PROMPT_FORMAT_H

#include "models/model_prompt.h"

#define TEST_SYNTHETIC_FORMAT_NAME "test_synthetic_format"
#define TEST_SYNTHETIC_DEFAULT_EFFORT 50u
#define TEST_SYNTHETIC_CALLS_BEGIN "<|calls|>"
#define TEST_SYNTHETIC_CALLS_END "<|/calls|>"
#define TEST_SYNTHETIC_CALL_BEGIN "<|call|>"
#define TEST_SYNTHETIC_CALL_ARGUMENTS "<|args|>"
#define TEST_SYNTHETIC_CALL_END "<|/call|>"

/* Never NULL in a build of a model: model_registry_check refuses a checkpoint whose format the build lacks */
const struct model_prompt_format *test_prompt_format(void);

extern const struct model_prompt_format test_synthetic_prompt_format;

#endif
