#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The client behind the README's speed table: what one user, several users and long prompts get from a running server.

    python3 tools/measure/speed_table.py --port=8000 --sessions=6 --output=speed.json

It asks an OpenAI-compatible server over HTTP (/v1/chat/completions, streamed) and reads its token counter
(/metrics, vllm:generation_tokens_total). It starts, stops and sets up nothing: the server's own command decides the
model, the context of a session and the number of sessions. Every request is at temperature 0. The cells:

  cold N             a prompt of about N tokens that the server has not seen, alone. Tokens read / time to the first
                     token.
  one user, KIND     a story (at most 256 tokens), a program (256, thinking off), an explanation (400, thinking off).
                     Tokens after the first / time from the first to the last.
  N users, KIND      N different requests of at most 256 tokens at the same moment. All tokens after each first one /
                     time from the earliest first token to the latest last one.
  N writing          N users in the middle of long stories. The server's counter over five seconds, from one second
                     after the last of them began to write.
  N beside a cold 60K  N users (three, or one less than the sessions) write stories; 1.5 s later a cold prompt of about
                     60,000 tokens arrives. Their tokens a second until its first token, and the time to that token.

Each cell is measured once a turn (cold 2K twice) and its median over the turns is printed; the longest pause of any
user is printed beside the cells with several users. The cold prompts are pieces of a source text, no piece twice in a
run; by default this repository's own sources, so give --source to compare two releases on the same text. The number
of tokens a prompt had is the server's own count. Standard library only.
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

CHARACTERS_A_TOKEN = 3.4  # of C source text, for the length of a cold prompt
COLD_LENGTHS = (60000, 8000, 2000, 2000)
USERS = (2, 3, 4, 5, 8, 12, 16, 18)
WRITERS = (4, 8, 12, 16)
LONG_PROMPT = 60000
ANSWER_TOKENS = 256
STORY_TOKENS = 4000
SETTLE_SECONDS = 1.0
WINDOW_SECONDS = 5.0
ARRIVAL_SECONDS = 1.5
START_LIMIT_SECONDS = 60.0
REQUEST_LIMIT_SECONDS = 600
THINKING_OFF = {"thinking": {"type": "disabled"}}
TOKEN_COUNTER = "vllm:generation_tokens_total"

STORIES = ["Write a long story about %s." % subject for subject in (
    "a lighthouse", "a clock maker", "a river in winter", "a night train", "a baker's daughter", "an old bridge",
    "a lost letter", "a mountain school", "a glass blower", "an empty island", "a stolen painting",
    "a village doctor", "a long drought", "a secret garden", "a broken radio", "an honest thief",
    "a snowed-in inn", "a ferry man")]
PROGRAMS = [
    "Write a C program that reads integers from standard input, sorts them with merge sort and prints them. "
    "Code only.",
    "Write a Python program that plays tic-tac-toe between a person and the computer in the terminal, the "
    "computer choosing by minimax. Code only.",
    "Write a C program with a hash table for string keys: insert, look up, delete and resize, and a main "
    "function that tries each. Code only.",
    "Write a JavaScript class for a binary search tree with insert, search, delete and in-order traversal, "
    "and an example of its use. Code only.",
]
EXPLANATION = ("Write a detailed step-by-step explanation of how a hash map works, including collision handling, "
               "resizing, and time complexity. Be thorough.")

class Server:
    """One OpenAI-compatible server: streamed answers and the lifetime token counter."""

    def __init__(self, options):
        self.host, self.port, self.model = options.host, options.port, options.model
        self.headers = {"Content-Type": "application/json"}
        if options.key_variable:
            self.headers["Authorization"] = "Bearer " + os.environ[options.key_variable]

    def answer(self, text, most, more=None, stop=None, times=None):
        """Streams one answer. times gets the moment of each piece as it comes; stop, when set, leaves the answer."""
        times = [] if times is None else times
        body = {"model": self.model, "max_tokens": most, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": text}],
                **(more or {})}
        pieces, usage = [], {}
        start = time.monotonic()
        connection = http.client.HTTPConnection(self.host, self.port, timeout=REQUEST_LIMIT_SECONDS)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body).encode(), self.headers)
            reply = connection.getresponse()
            if reply.status != 200:
                raise RuntimeError("status %d: %s" % (reply.status, reply.read()[:300]))
            for line in reply:
                if stop is not None and stop.is_set():
                    break
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[len(b"data: "):])
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                    if piece:
                        times.append(time.monotonic())
                        pieces.append(piece)
        finally:
            connection.close()
        left = stop is not None and stop.is_set()
        if not left and not (times and usage.get("prompt_tokens") and usage.get("completion_tokens")):
            raise RuntimeError("an answer came without text or without its token counts")
        return {"start": start, "times": times, "read": usage.get("prompt_tokens", 0),
                "made": usage.get("completion_tokens", 0), "text": "".join(pieces)}

    def made(self):
        """(the moment, all tokens the server has generated since it started)"""
        connection = http.client.HTTPConnection(self.host, self.port, timeout=REQUEST_LIMIT_SECONDS)
        try:
            connection.request("GET", "/metrics", headers=self.headers)
            lines = connection.getresponse().read().decode().splitlines()
            now = time.monotonic()
        finally:
            connection.close()
        values = [float(line.split()[-1]) for line in lines if line.startswith(TOKEN_COUNTER)]
        if not values:
            raise RuntimeError("the server's /metrics has no " + TOKEN_COUNTER)
        return now, sum(values)


class Together:
    """Requests sent at the same moment, each from its own thread; the first error is raised by finish()."""

    def __init__(self, calls):
        self.answers = [None] * len(calls)
        self.errors = []
        self.threads = [threading.Thread(target=self.run, args=(index, call)) for index, call in enumerate(calls)]
        for thread in self.threads:
            thread.start()

    def run(self, index, call):
        try:
            self.answers[index] = call()
        except Exception as error:  # kept for the main thread
            self.errors.append(error)

    def finish(self):
        for thread in self.threads:
            thread.join()
        if self.errors:
            raise self.errors[0]
        return self.answers


def longest_pause(all_times, begin=float("-inf"), end=float("inf")):
    """The longest time in seconds between two pieces of one user that overlaps begin to end."""
    pauses = [later - earlier for times in all_times for earlier, later in zip(times, times[1:])
              if later >= begin and earlier <= end]
    return max(pauses, default=0.0)


class Table:
    def __init__(self, server, source, sessions, thinking_off):
        self.server, self.source, self.sessions, self.thinking_off = server, source, sessions, thinking_off
        self.position = self.cold_prompts = 0
        self.cells = {}

    def note(self, name, unit, value, **more):
        cell = self.cells.setdefault(name, {"unit": unit, "values": []})
        cell["values"].append(value)
        for key, each in more.items():
            cell.setdefault(key, []).append(each)

    def cold(self, tokens):
        """Reads a prompt that no request of this run has had before."""
        length = int(tokens * CHARACTERS_A_TOKEN)
        if self.position + length > len(self.source):
            raise RuntimeError("the source text is used up: give a longer --source or fewer --turns")
        self.cold_prompts += 1
        piece = self.source[self.position:self.position + length]
        self.position += length
        question = "Text %d of %d. What does this source do?\n" % (self.cold_prompts, tokens)
        return self.server.answer(question + piece, 1)

    def cold_alone(self, tokens):
        answer = self.cold(tokens)
        seconds = answer["times"][0] - answer["start"]
        self.note("cold %d" % tokens, "tok/s", answer["read"] / seconds, read=answer["read"],
                  first_token_seconds=seconds)

    def one_user(self):
        for kind, text, most, more in (("story", STORIES[0], ANSWER_TOKENS, None),
                                       ("code", PROGRAMS[0], ANSWER_TOKENS, self.thinking_off),
                                       ("prose", EXPLANATION, 400, self.thinking_off)):
            answer = self.server.answer(text, most, more)
            times = answer["times"]
            if times[-1] <= times[0]:
                raise RuntimeError("one user, %s: the answer came in one piece" % kind)
            self.note("one user, " + kind, "tok/s", (answer["made"] - 1) / (times[-1] - times[0]), text=answer["text"])

    def users(self, count, kind, texts, more):
        answers = Together([lambda text=text: self.server.answer(text, ANSWER_TOKENS, more)
                            for text in texts[:count]]).finish()
        first = min(answer["times"][0] for answer in answers)
        last = max(answer["times"][-1] for answer in answers)
        made = sum(answer["made"] - 1 for answer in answers)
        self.note("%d users, %s" % (count, kind), "tok/s", made / (last - first),
                  pause_ms=1000 * longest_pause([answer["times"] for answer in answers]),
                  text=[answer["text"] for answer in answers])

    def write_until(self, stop, first_story, step, written):
        """One user who begins the next story when one ends; written gets the times of each."""
        for text in STORIES[first_story::step]:
            if stop.is_set():
                return
            written.append([])
            self.server.answer(text, STORY_TOKENS, None, stop, written[-1])
        if not stop.is_set():
            raise RuntimeError("a user ran out of stories")

    def writers(self, count):
        stop, written = threading.Event(), [[] for _ in range(count)]
        return stop, written, Together([lambda index=index: self.write_until(stop, index, count, written[index])
                                        for index in range(count)])

    def writing(self, count):
        stop, written, group = self.writers(count)
        try:
            limit = time.monotonic() + START_LIMIT_SECONDS
            while not all(stories and stories[0] for stories in written):
                if time.monotonic() > limit or group.errors:
                    raise RuntimeError("not all %d users began to write" % count)
                time.sleep(0.02)
            time.sleep(SETTLE_SECONDS)
            begin, before = self.server.made()
            time.sleep(WINDOW_SECONDS)
            end, after = self.server.made()
        finally:
            stop.set()
        group.finish()
        self.note("%d writing" % count, "tok/s", (after - before) / (end - begin),
                  pause_ms=1000 * longest_pause([times for stories in written for times in stories], begin, end))

    def beside(self, count):
        stop, written, group = self.writers(count)
        try:
            time.sleep(ARRIVAL_SECONDS)
            begin, before = self.server.made()
            answer = self.cold(LONG_PROMPT)
            end, after = self.server.made()
        finally:
            stop.set()
        group.finish()
        first = answer["times"][0]
        self.note("%d beside a cold 60K" % count, "tok/s", (after - before) / (end - begin),
                  pause_ms=1000 * longest_pause([times for stories in written for times in stories], begin, first),
                  read=answer["read"], first_token_seconds=first - answer["start"])

    def turn(self):
        for tokens in COLD_LENGTHS:
            self.cold_alone(tokens)
        self.one_user()
        for count in USERS:
            if count <= self.sessions:
                self.users(count, "stories", STORIES, None)
            if count <= min(self.sessions, len(PROGRAMS)):
                self.users(count, "code", PROGRAMS, self.thinking_off)
        for count in WRITERS:
            if count <= self.sessions:
                self.writing(count)
        if self.sessions > 1:
            self.beside(min(3, self.sessions - 1))

    def lines(self):
        for name, cell in self.cells.items():
            line = "%-24s %9.1f %s" % (name, statistics.median(cell["values"]), cell["unit"])
            if "first_token_seconds" in cell:
                line += "   first token %.3f s after %d tokens" % (statistics.median(cell["first_token_seconds"]),
                                                                    statistics.median(cell["read"]))
            if "pause_ms" in cell:
                line += "   longest pause %.0f ms" % max(cell["pause_ms"])
            yield line


def own_sources():
    """This repository's C and CUDA sources in the order of their names, as one text."""
    folder = Path(__file__).resolve().parents[2] / "source"
    files = sorted(path for path in folder.rglob("*") if path.suffix in (".c", ".h", ".cu", ".cuh"))
    return "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="anemone", help="the model name in each request")
    parser.add_argument("--sessions", type=int, required=True, help="how many users the server holds at once")
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--source", type=Path, help="a long text file for the cold prompts")
    parser.add_argument("--thinking_off", type=json.loads, default=THINKING_OFF,
                        help="JSON fields that switch a server's thinking off")
    parser.add_argument("--key_variable", help="name of the environment variable that holds the server's key")
    parser.add_argument("--output", type=Path, help="a JSON file for every value and answer")
    options = parser.parse_args()
    if options.sessions < 1 or options.turns < 1:
        parser.error("--sessions and --turns are at least 1")
    source = options.source.read_text(encoding="utf-8", errors="replace") if options.source else own_sources()
    table = Table(Server(options), source, options.sessions, options.thinking_off)
    table.cold(8000)  # the first requests warm the server up and are not counted
    table.server.answer("Say hello.", 8)
    for turn in range(options.turns):
        table.turn()
        print("turn %d of %d done" % (turn + 1, options.turns), file=sys.stderr, flush=True)
        if options.output:
            options.output.write_text(json.dumps({"sessions": options.sessions, "cells": table.cells}, indent=1))
    for line in table.lines():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
