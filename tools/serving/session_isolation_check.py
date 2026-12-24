#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sessions of a running server kept apart: session_isolation_check.py [--port N] [--parts usadlceiv] [--records N]
[--same_texts].

A client of a keyless server on 127.0.0.1, its model loaded. Each part prints a JSON line a check; a wrong answer, an
error or a server gone ends the run with exit 1. Every request has a code of five digits of its own and, in u and a, a
record to copy: both can be read off the answer, whatever the rest of it says. --raw=FILE keeps every answer with the
one the same request got alone. The parts:
  u  16 users behind one long shared head, all at once, twice
  s  a shared head cut at and around the sizes prompts are kept by, with tails of 1 to 129 words, 12 at a time
  a  32 requests at once, each with records of its own; then twice an abort storm, the same 32 with 16 of them dropped
     after 50 to 800 ms, when most still wait for a slot
  d  behind a: the dropped ones asked again, one by one
  l  clients that leave late: 8 with prompts of 20,000 to 41,000 tokens, gone after 10 to 80 % of it by the server's
     statistics, and 8 gone at the 5th to 120th text of a streamed answer. First one at a time beside two ordinary
     streams, each asking the same again once the server has ended it, then all at once with 12 that stay, asking again
     at once. The 12 and the two streams draw at T=1 with seeds, the others are greedy. At least 8 must have left in
     their prompt, 8 in their answer, and 8 have found more than 1,000 tokens kept of what they left. Going on from kept
     tokens cuts the rest of a prompt into other steps, which some recipes round differently; so the same question is
     also asked behind one head after a longer request over that head was answered, and after its client left, and
     behind a prompt left in its last steps, and a finished one of its length: the same tokens kept, the same steps, so
     the same text on any split
     Of each answer with nothing beside it (the first ones and the two comparisons') usage's cached tokens and the
     prompt rows the server's steps ran (/metrics, with --metrics=1) make the prompt
  c  the same count where a prompt goes on from a finished one shortly before its end: 4 prompts of about 8,000 tokens,
     each asked again with its last 2 to 130 records replaced
  e  edges: one token, one word, white space, emoji, a stop text, T=1 with a seed
  i  17 images with a number of their own each, every one alone, then 16 and 17 in one request, read in order: an image
     taken for another shows as the other's number (a split that serves images)
  v  a function in the middle of a long document (--records lines, about 25 tokens each), copied word for word
Each answer is of one kind: refused (no text), other (it holds a code or a record of another request that its own does
not), wrong (its own code or record is missing), same (as asked alone), cut (one is the beginning of the other), drawn
(another text than alone, its code and record right: a recipe whose sums depend on the rows of a step may do that
beside other sessions), misread (asked alone, nothing beside it, and yet without its own code or record: the model's).
Refused, other and wrong fail the check; the rest are counted. With --same_texts cut and drawn fail it too, and in e an
answer that the same request does not get again: for a server that promises a request's text whatever runs beside it and
whatever was kept of it. PP5 does at its defaults (docs/USAGE.md, --prefill_prompt_chunks); on a tensor-parallel split
a text may follow the steps its prompt was read in and the draft (--prefix_reuse, --tp_head_mma). Each answer that
differs is shown with the characters from there on, beside and alone, and with what the server's statistics tell of its
prompt: the steps that read it, here and alone, by kind, and how many other prompts were being read meanwhile. With none
its chunks held no other user's rows; with some they may have.
The abort storm and the block-boundary tails follow HalfVulpes/Deepinfer-SM80's serving tests."""
import argparse
import base64
import http.client
import json
import random
import re
import struct
import sys
import threading
import time
import zlib

TONGUES = ('Answer in English.', 'Antworte auf Deutsch.', 'Rispondi in italiano.', 'Réponds en français.')
HEAD_SIZES = (64, 128, 512, 1024, 1025, 1150)
TAIL_SIZES = (1, 2, 3, 5, 7, 127, 128, 129)
IMAGE_COUNTS = (16, 17)
IMAGE_SIDE = 224
REQUEST_SECONDS = 900
SHOWN_CHARACTERS = 40  # of a text from where it differs
SAME_TEXT_PARTS = 'usadlce'  # those that ask a request more than once
KINDS = ('same', 'cut', 'drawn', 'misread', 'refused', 'other', 'wrong')  # of an answer; from misread on named in a row
USERS = 16
STORM = 32
STORM_TOKENS = 220
KEPT, DROPPED = range(0, STORM, 2), range(1, STORM, 2)
LATE = 8  # clients that leave in their prompt, and as many in their answer
LATE_STAY = 12
LATE_LEAST = 8  # requests of each kind for part l to count
KEPT_LEAST = 1000
HALF_LEAST = 4  # longer requests left behind their head for that comparison to count
END_PAIRS, END_LEAST = 6, 3  # prompts left in their last steps, and how many of them must count
END_WORDS = 110  # single-token words behind a prompt's question, the last steps' rows among them
END_STEP, END_REST = 64, 50  # a prompt of so many tokens over whole large steps ends in small ones
END_BEFORE, END_WHOLE = 420, 128  # it leaves in the large steps before them; the last rows whose state is whole
FILLERS = 12  # short requests at once: more than the slots, so none holds a long prompt any more
WATCH_SECONDS = 0.05
RECORD_TRIES = 40  # for the statistics to hold a request that was just answered
ENDED_SECONDS = 10
# a digit's lit bars on a display of seven: top, upper left, upper right, middle, lower left, lower right, bottom
DIGITS = ('1110111', '0010010', '1011101', '1011011', '0111010', '1101011', '1101111', '1010010', '1111111', '1111011')
BAR = 12


def records(tag, count):
    return '\n'.join(f'{tag} record {i}: valve {i * 7919 % 9973} moved {i * 31 % 97} mm, pump {i * 17 % 41} held.'
                     for i in range(count))


def own_records(tag, count, chance):
    return [f'{tag} record {i}: valve {chance.randrange(1000, 10000)} moved {chance.randrange(100, 1000)} mm, pump '
            f'{chance.randrange(100, 1000)} held.' for i in range(count)]


def codes(count, seed):
    return [str(code) for code in random.Random(seed).sample(range(10000, 100000), count)]


def request_of(content, limit, system=None, **more):
    messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': content}]
    return {'model': 'anemone', 'temperature': 0, 'top_p': 1, 'max_tokens': limit, 'thinking': {'type': 'disabled'},
            'messages': messages, **more}


def png(rows):
    def part(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    rows = b''.join(b'\0' + row for row in rows)
    return (b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', IMAGE_SIDE, IMAGE_SIDE, 8, 2, 0, 0, 0)) +
            part(b'IDAT', zlib.compress(rows)) + part(b'IEND', b''))


def number_png(number):
    """Two digits in black bars on white."""
    lit = [[False] * IMAGE_SIDE for _ in range(IMAGE_SIDE)]
    for place, digit in enumerate(divmod(number, 10)):
        left, top, wide, high = 30 + place * 92, 42, 72, 140
        half = (high - BAR) // 2
        bars = ((left, top, wide, BAR), (left, top, BAR, half + BAR), (left + wide - BAR, top, BAR, half + BAR),
                (left, top + half, wide, BAR), (left, top + half, BAR, half + BAR),
                (left + wide - BAR, top + half, BAR, half + BAR), (left, top + high - BAR, wide, BAR))
        for shown, (x, y, across, down) in zip(DIGITS[digit], bars):
            for row in range(y, y + down) if shown == '1' else ():
                lit[row][x:x + across] = [True] * across
    return png([b''.join(b'\0\0\0' if dark else b'\xff\xff\xff' for dark in row) for row in lit])


def picture(data):
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}


def kind_of(answer, alone, own, marks, requests):
    """What an answer is; marks: what each request's answer must hold."""
    text, reference = answer.get('text'), alone[own].get('text') or ''
    if text is None:
        return 'refused'
    if text == reference and answer is not alone[own]:
        return 'same'
    asked = json.dumps(requests[own], ensure_ascii=False)
    if any(mark in text and mark not in asked for at, others in enumerate(marks) if at != own for mark in others):
        return 'other'
    if not all(mark in text for mark in marks[own]):
        return 'misread' if answer is alone[own] else 'wrong'
    if text == reference:
        return 'same'
    return 'cut' if text.startswith(reference) or reference.startswith(text) else 'drawn'


def difference(answer, alone):
    """Where the text leaves the one alone: the character's place and both texts from there on."""
    text, reference = answer['text'], alone.get('text') or ''
    shorter = min(len(text), len(reference))
    at = next((i for i in range(shorter) if text[i] != reference[i]), shorter)
    return {'character': at, 'beside': text[at:at + SHOWN_CHARACTERS], 'alone': reference[at:at + SHOWN_CHARACTERS]}


class Check:
    def __init__(self, port, raw=None, same_texts=False):
        self.port, self.failed, self.raw, self.storm, self.clients = port, 0, raw, None, {}
        self.same_texts = same_texts
        self.reads = {}  # of each client, a request each: when its prompt was being read, from and to
        self.rows_of = []  # of each answer with nothing beside it: its prompt, cached tokens, prompt rows run

    def row(self, kind, passed, **values):
        self.failed += not passed
        print(json.dumps({'kind': kind, 'passed': bool(passed), **values}, ensure_ascii=False), flush=True)

    def connected(self):
        """A connection to the server and its address, one no request had before: the server's records name it."""
        while True:
            connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=REQUEST_SECONDS)
            connection.connect()
            client = '%s:%d' % connection.sock.getsockname()
            if self.clients.setdefault(client, connection) is connection:
                return connection, client
            connection.close()

    def asked(self, request, drop_after=None, drop_at=None):
        """The answer's text and counts; {'error': ...} for anything else. drop_after: seconds until the client goes, or
        a function of the client's address that returns when it is to go; drop_at: the text of a streamed answer it goes
        at."""
        connection, sent = None, time.perf_counter()
        try:
            connection, client = self.connected()
            self.reads[client] = sent, float('inf')
            connection.request('POST', '/v1/chat/completions', json.dumps(request),
                               {'Content-Type': 'application/json'})
            if drop_after is not None:
                drop_after(client) if callable(drop_after) else time.sleep(drop_after)
                self.reads[client] = sent, time.perf_counter()
                return {'dropped': True, 'client': client}
            reply = connection.getresponse()
            if drop_at is not None:
                texts = 0
                for line in reply:
                    texts += line.startswith(b'data: {') and bool(
                        (json.loads(line[6:])['choices'] or [{}])[0].get('delta', {}).get('content'))
                    if texts == drop_at:
                        break
                reply.close()
                self.reads[client] = sent, time.perf_counter()
                return {'dropped': True, 'client': client}
            raw = reply.read()
            if reply.status != 200:
                return {'error': f'{reply.status} {raw[:200].decode(errors="replace")}'}
            answer = json.loads(raw)
            return {'text': answer['choices'][0]['message'].get('content') or '',
                    'finish': answer['choices'][0]['finish_reason'], 'prompt': answer['usage']['prompt_tokens'],
                    'made': answer['usage']['completion_tokens'],
                    'cached': (answer['usage'].get('prompt_tokens_details') or {}).get('cached_tokens'),
                    'client': client, 'steps': self.prompt_steps(client, sent)}
        except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
            return {'error': repr(error)[:200]}
        finally:
            if connection is not None:
                connection.close()

    def prompt_steps(self, client, sent):
        """The steps that read the prompt of a request that has ended, by kind; None: the server keeps no statistics."""
        for _ in range(RECORD_TRIES):
            connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=REQUEST_SECONDS)
            try:
                connection.request('GET', '/v1/anemone/stats')
                found = json.loads(connection.getresponse().read())
                for record in found['finished'] + found['requests']:
                    if record['identity']['client'] == client and record['output']['finish_reason']:
                        began = sent + (record['timeline']['queue_wait_ms'] or 0) / 1000
                        self.reads[client] = began, began + (record['prompt']['prefill_elapsed_ms'] or 0) / 1000
                        return {kind: count for kind, count in record['prompt']['steps_by_kind'].items() if count}
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
                break
            finally:
                connection.close()
            time.sleep(WATCH_SECONDS)
        self.reads[client] = sent, time.perf_counter()
        return None

    def prompts_beside(self, client):
        """How many other prompts were being read while this one was."""
        began, ended = self.reads[client]
        others = [span for other, span in list(self.reads.items()) if other != client]
        return sum(start < ended and end > began for start, end in others)

    def rows_read(self):
        """The prompt rows the server's steps have run, once none runs; None: it serves no /metrics."""
        last = None
        while True:
            connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=REQUEST_SECONDS)
            try:
                connection.request('GET', '/metrics')
                found = re.search(rb'^anemone_prefill_tokens_total\S* (\S+)$', connection.getresponse().read(), re.M)
            finally:
                connection.close()
            if not found or last == (last := float(found[1])):
                return found and int(last)
            time.sleep(WATCH_SECONDS)

    def counted(self, request):
        """The answer to a request with nothing beside it; its prompt, cached tokens and rows read go into rows_of."""
        before = self.rows_read()
        answer = self.asked(request)
        if before is not None and 'error' not in answer:
            self.rows_of.append((answer['prompt'], answer['cached'] or 0, self.rows_read() - before))
        return answer

    def rows_add_up(self, kind):
        other = [row for row in self.rows_of if row[1] + row[2] != row[0]]
        if self.rows_of:
            self.row(f'{kind}: cached tokens and rows read make the prompt', not other, asked=len(self.rows_of),
                     kept=sum(cached > KEPT_LEAST for _, cached, _ in self.rows_of), other=other)
        self.rows_of = []

    def cached(self):
        chance, marks, requests = random.Random(73), [], []
        for i, (code, again, replaced) in enumerate(zip(codes(4, 79), codes(4, 83), (2, 15, 50, 130))):
            log = own_records(f'count{i}', 400, chance)
            for own, kept in ((code, log), (again, log[:-replaced])):
                place = chance.randrange(len(kept))
                marks.append((own, kept[place].partition(': ')[2]))
                requests.append(request_of('\n'.join(kept) + f'\nMy code is {own}. Write my code, then copy record '
                                           f'{place} word for word.', 60))
        answers = [self.counted(request) for request in requests]
        self.answers_own('a prompt and one that leaves it shortly before its end', answers, answers, marks, requests)
        self.rows_add_up('a prompt and one that leaves it shortly before its end')

    def together(self, requests, drops=None):
        answers = [None] * len(requests)

        def one(i):
            answers[i] = self.asked(requests[i], drops[i] if drops else None)
        threads = [threading.Thread(target=one, args=(i,)) for i in range(len(requests))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return answers

    def answers_own(self, kind, answers, alone, marks, requests, owns=None):
        """answers[i] is request owns[i]'s (default i's); alone holds every request's asked alone."""
        owns = list(owns or range(len(answers)))
        kinds = [kind_of(answer, alone, own, marks, requests) for answer, own in zip(answers, owns)]
        counts = {name: kinds.count(name) for name in KINDS}
        for answer, own, name in zip(answers, owns, kinds):
            if self.raw:
                print(json.dumps({'check': kind, 'request': own, 'kind': name, 'marks': marks[own], 'beside': answer,
                                  'alone': alone[own]}, ensure_ascii=False), file=self.raw, flush=True)
        failing = ('refused', 'other', 'wrong') + (('cut', 'drawn') if self.same_texts else ())
        differs = [{'request': own, **difference(answer, alone[own]), 'steps': answer['steps'],
                    'steps_alone': alone[own].get('steps'), 'prompts_beside': self.prompts_beside(answer['client'])}
                   for answer, own, name in zip(answers, owns, kinds) if name in ('cut', 'drawn')]
        self.row(kind, not sum(counts[name] for name in failing), asked=len(answers), **counts,
                 failed=[(own, name) for own, name in zip(owns, kinds) if name in KINDS[3:] or name in failing],
                 **({'differences': differs} if differs else {}))

    def users(self):
        log = own_records('shared', 170, random.Random(17))
        head = 'You keep the log of a pumping station.\n' + '\n'.join(log)
        marks = [(code, log[i * 9].partition(': ')[2]) for i, code in enumerate(codes(USERS, 19))]
        requests = [request_of(f'My code is {code}. {TONGUES[i % len(TONGUES)]} Write my code, then copy record '
                               f'{i * 9} of the log word for word, untranslated.', 80, head, user=f'user{i}')
                    for i, (code, _) in enumerate(marks)]
        alone = [self.asked(request) for request in requests]
        self.answers_own('users, each alone', alone, alone, marks, requests)
        for turn in (1, 2):
            self.answers_own(f'users at once, turn {turn}', self.together(requests), alone, marks, requests)

    def tails(self):
        items = [f'item{i}' for i in range(max(HEAD_SIZES))]
        marks = [(code,) for code in codes(len(HEAD_SIZES) * len(TAIL_SIZES), 23)]
        requests = []
        for size in HEAD_SIZES:
            for tail in TAIL_SIZES:
                at = len(requests)
                requests.append(request_of(f'{" ".join(items[:size])}\n{"so " * tail}The code is {marks[at][0]}. '
                                           'Repeat the code alone.', 12, user=f'user{at % USERS}'))
        alone = [self.asked(request) for request in requests]
        self.answers_own('heads and tails, each alone', alone, alone, marks, requests)
        order = random.Random(7).sample(range(len(requests)), len(requests))
        for at in range(0, len(order), 12):
            part = order[at:at + 12]
            self.answers_own(f'heads and tails from {at}', self.together([requests[i] for i in part]), alone, marks,
                             requests, part)

    def storm_base(self):
        """The storms' requests, each asked alone, then all at once with nobody leaving; seed: the statistics' name."""
        if self.storm:
            return self.storm
        chance, marks, requests = random.Random(11), [], []
        for i, code in enumerate(codes(STORM, 13)):
            log = own_records(f'storm{i}', 40 + 60 * (i % 8), chance)
            place = chance.randrange(len(log))
            marks.append((code, log[place].partition(': ')[2]))
            requests.append(request_of('\n'.join(log) + f'\nMy code is {code}. Write my code, then copy record {place} '
                                       'word for word, then write a long story about it.', STORM_TOKENS,
                                       user=f'user{i % USERS}', seed=STORM + i))
        alone = [self.asked(request) for request in requests]
        self.storm = alone, marks, requests
        self.answers_own('storm, each alone', alone, *self.storm)
        answers = self.together(requests)
        self.answers_own('all at once, nobody leaves: the ones kept below', answers[::2], *self.storm, KEPT)
        self.answers_own('all at once, nobody leaves: the ones dropped below', answers[1::2], *self.storm, DROPPED)
        return self.storm

    def abort_storm(self):
        chance, (alone, marks, requests) = random.Random(29), self.storm_base()
        for turn in (1, 2):
            drops = [chance.uniform(0.05, 0.8) if i % 2 else None for i in range(STORM)]
            self.answers_own(f'abort storm {turn}, the requests kept', self.together(requests, drops)[::2], *self.storm,
                             KEPT)

    def watched(self, seen, is_over):
        """Until is_over: the last record the server's statistics show of each client's request."""
        while not is_over.wait(WATCH_SECONDS):
            connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=REQUEST_SECONDS)
            try:
                connection.request('GET', '/v1/anemone/stats')
                found = json.loads(connection.getresponse().read())
                for record in found['finished'] + found['requests']:
                    seen[record['identity']['client']] = record
            except (OSError, ValueError, http.client.HTTPException):
                pass
            finally:
                connection.close()

    def late_base(self):
        """The late leavers' requests (the long ones, those that leave in their answer, those that stay) asked alone.
        The ones that stay are asked last, so no slot holds a leaver's prompt any more, and at T=1 with a seed, so that
        drawn and greedy requests share steps."""
        chance, marks, requests = random.Random(41), [], []
        for i, code in enumerate(codes(LATE + LATE + LATE_STAY, 43)):
            log = own_records(f'late{i}', 1000 + 150 * i if i < LATE else 60 + 60 * (i % 6), chance)
            place = chance.randrange(len(log))
            marks.append((code, log[place].partition(': ')[2]))
            requests.append(request_of('\n'.join(log) + f'\nMy code is {code}. Write my code, then copy record {place} '
                                       'word for word, then write a long story about it.', STORM_TOKENS,
                                       user=f'user{i % USERS}') |
                            ({'temperature': 1, 'seed': i} if i >= LATE + LATE else {}))
        alone = [self.counted(request) for request in requests]
        self.answers_own('late ones, each alone', alone, alone, marks, requests)
        return alone, marks, requests

    @staticmethod
    def read_to(seen, client, share):
        """Until the server has read that share of the client's prompt."""
        began = time.perf_counter()
        while time.perf_counter() - began < REQUEST_SECONDS:
            prompt = seen.get(client, {}).get('prompt')
            if prompt and prompt['processed_tokens'] >= share * prompt['rendered_tokens'] > 0:
                return
            time.sleep(WATCH_SECONDS / 2)

    @staticmethod
    def ended(seen, client):
        """The client's last record, once the server has ended its request: its slot is free again."""
        began = time.perf_counter()
        while time.perf_counter() - began < ENDED_SECONDS and not (
                seen.get(client) and seen[client]['output']['finish_reason']):
            time.sleep(WATCH_SECONDS / 2)
        return seen.get(client) or {'prompt': {}, 'decode': {}, 'output': {}}

    def fill(self, turn):
        """Other prompts into every slot."""
        self.together([request_of(f'Count from {turn * FILLERS + k} on.', 40) for k in range(FILLERS)])

    def half_read(self, seen):
        """The records behind the head, a question's own and the longer request's, are more than a prefill cone (2,414
        tokens) and less than a slot's kept lag (3,968): a question goes on from the head's end whatever was read
        behind it, in the same steps."""
        chance, marks, requests, longer, shares = random.Random(59), [], [], [], []
        for i, code in enumerate(codes(LATE, 61)):
            log, tail = own_records(f'head{i}', 150 + 20 * i, chance), own_records(f'tail{i}', 130, chance)
            own = own_records(f'own{i}', 150, chance)
            place = chance.randrange(len(log))
            marks.append((code, log[place].partition(': ')[2]))
            requests.append(request_of('\n'.join(log + own) + f'\nMy code is {code}. Write my code, then copy head{i} '
                                       f'record {place} word for word, then write a long story about it.',
                                       STORM_TOKENS))
            longer.append(request_of('\n'.join(log + tail) + '\nSay done.', 1))
            shares.append(len(log) / (len(log) + len(tail)) + 0.05)
        answered, again, found = [], [], []
        for i in range(LATE):
            for is_left in (False, True):
                self.fill(2 * i + is_left)
                if not is_left:
                    self.asked(longer[i])
                    answered.append(self.counted(requests[i]))
                    continue
                client = self.asked(longer[i], lambda client, i=i: self.read_to(seen, client, shares[i])).get('client')
                record = self.ended(seen, client)
                again.append(self.counted(requests[i]))
                found.append((record['prompt'].get('reused_tokens'), record['prompt'].get('processed_tokens'),
                              record['output'].get('finish_reason')))
        self.answers_own('behind one head, its longer request answered', answered, answered, marks, requests)
        kind = 'behind one head, its longer request left, against answered'
        self.answers_own(kind, again, answered, marks, requests)
        pairs = [(one.get('cached'), other.get('cached'), one.get('text') == other.get('text'))
                 for one, other in zip(answered, again)]
        counted = [pair for pair, (_, _, reason) in zip(pairs, found)
                   if reason == 'cancelled' and pair[0] == pair[1] and (pair[0] or 0) > KEPT_LEAST]
        self.row(f'{kind}: tokens kept, the same text',
                 len(counted) >= HALF_LEAST and all(same for _, _, same in counted), counted=len(counted), pairs=pairs,
                 left=found)

    def end_read(self, seen):
        """A prompt left in its last steps and asked again, against the same one asked behind a finished prompt of its
        length that has other words from there on: the same tokens kept, the same steps."""
        chance, ends, marks, requests, after_left, after_answered, found = random.Random(67), 2, [], [], [], [], []
        for i, code in enumerate(codes(END_PAIRS, 71)):
            log = own_records(f'end{i}', 200 + 25 * i, chance)
            place = chance.randrange(len(log))
            marks.append((code, log[place].partition(': ')[2]))

            def asking(words, limit=STORM_TOKENS, head='\n'.join(log) + f'\nMy code is {code}. Write it, then copy '
                       f'record {place}, then write a story. The words behind this mean nothing:'):
                return request_of(head + words, limit)
            before = self.asked(asking('', 1))['prompt']
            length = self.asked(asking(' so' * END_WORDS, 1))['prompt']
            words = END_WORDS + (END_REST - length) % END_STEP
            length += words - END_WORDS
            requests.append(asking(' so' * words))
            self.fill(2 * i)
            client = self.asked(requests[i], lambda client, length=length: self.read_to(
                seen, client, (length - END_BEFORE) / length)).get('client')
            record = self.ended(seen, client)
            after_left.append(self.counted(requests[i]))
            kept, answer = after_left[i].get('cached') or 0, None
            for _ in range(2):  # again if the template puts more tokens behind a prompt than thought
                own = kept - (before - ends)
                if record['output'].get('finish_reason') != 'cancelled' or not 0 < own < words:
                    break
                self.fill(2 * i + 1)
                self.asked(asking(' so' * own + ' no' * (words - own), 1))
                answer = self.counted(requests[i])
                if answer.get('cached') == kept:
                    break
                ends += kept - (answer.get('cached') or 0)
            after_answered.append(answer or after_left[i] | {'cached': None})
            found.append((length, record['prompt'].get('processed_tokens'), record['output'].get('finish_reason')))
        kind = 'left in the last steps of its prompt, against behind a finished one'
        self.answers_own('behind a finished prompt of the same length', after_answered, after_answered, marks, requests)
        self.answers_own(kind, after_left, after_answered, marks, requests)
        pairs = [(one.get('cached'), other.get('cached'), one.get('text') == other.get('text'))
                 for one, other in zip(after_left, after_answered)]
        counted = [pair for pair, (length, _, _) in zip(pairs, found)
                   if pair[0] == pair[1] and pair[0] >= length - END_WHOLE]
        self.row(f'{kind}: tokens kept, the same text',
                 len(counted) >= END_LEAST and all(same for _, _, same in counted), counted=len(counted), pairs=pairs,
                 left=found)

    def late(self):
        chance, base, seen, is_over = random.Random(47), self.late_base(), {}, threading.Event()
        requests, leavers, stay = base[2], range(LATE + LATE), range(LATE + LATE, LATE + LATE + LATE_STAY)
        places = {'waiting': 0, 'prompt': 0, 'answer': 0, 'ended': 0, 'unseen': 0}
        watcher = threading.Thread(target=self.watched, args=(seen, is_over))
        watcher.start()

        def left(i):
            """Request i, its client gone on the way: the client's address."""
            if i < LATE:
                share = chance.uniform(0.1, 0.8)
                return self.asked(requests[i], lambda client: self.read_to(seen, client, share)).get('client')
            return self.asked(requests[i] | {'stream': True}, drop_at=chance.randrange(5, 121)).get('client')

        def placed(kind, gone):
            """Where the server had each one when it left: tokens reused, read and made."""
            time.sleep(1)
            found = []
            for client in gone:
                record = seen.get(client)
                made, read = (record['decode']['generated_tokens'], record['prompt']) if record else (0, {})
                places['unseen' if record is None else
                       'ended' if record['output']['finish_reason'] not in ('', 'cancelled') else
                       'waiting' if record['identity']['slot'] is None else 'answer' if made else 'prompt'] += 1
                found.append(record and (read['reused_tokens'], read['processed_tokens'], made,
                                         record['output']['finish_reason']))
            self.row(f'{kind}: tokens reused, read and made where each one left', True, left=found)

        beside, others, gone, again = threading.Event(), [], [], []

        def ordinary(at):
            while not beside.is_set():
                others.append((stay[at], self.asked(requests[stay[at]])))
                at = (at + 2) % LATE_STAY
        streams = [threading.Thread(target=ordinary, args=(at,)) for at in range(2)]
        for stream in streams:
            stream.start()
        for i in leavers:
            gone.append(left(i))
            self.ended(seen, gone[-1])
            again.append(self.asked(requests[i]))
        beside.set()
        for stream in streams:
            stream.join()
        placed('one at a time', gone)
        self.answers_own('one at a time, the same asked again', again, *base, leavers)
        self.answers_own('one at a time, the two streams beside', [answer for _, answer in others], *base,
                         [own for own, _ in others])
        cached = [answer.get('cached') or 0 for answer in again]
        self.row('one at a time, tokens found kept of what was left', sum(count > KEPT_LEAST for count in cached) >=
                 LATE_LEAST, cached=cached)

        self.half_read(seen)
        self.end_read(seen)
        self.rows_add_up('late ones')
        self.answers_own('late ones all at once, nobody leaves', self.together(requests), *base)
        gone, again = [None] * len(requests), [None] * len(requests)

        def one(i):
            if i in leavers:
                gone[i] = left(i)
            again[i] = self.asked(requests[i])
        order = random.Random(53).sample(range(len(requests)), len(requests))
        threads = [threading.Thread(target=one, args=(i,)) for i in order]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        placed('late storm', gone[:LATE + LATE])
        is_over.set()
        watcher.join()
        self.answers_own('late storm, the requests that stay', again[LATE + LATE:], *base, stay)
        self.answers_own('late storm, the same asked again at once', again[:LATE + LATE], *base, leavers)
        self.row('late storm, tokens found kept', True, cached=[answer.get('cached') for answer in again])
        self.row('where the late ones were', min(places['prompt'], places['answer']) >= LATE_LEAST, **places)

    def dropped_again(self):
        self.answers_own('the dropped requests again, one by one', [self.asked(self.storm[2][i]) for i in DROPPED],
                         *self.storm, DROPPED)

    def edges(self):
        people = '\U0001f469‍\U0001f52c\U0001f9ea你好 \U0001f1ee\U0001f1f9'
        cases = {'one token': (request_of('Say hello.', 1), lambda a: a['made'] == 1),
                 'one word': (request_of('Hi', 20), lambda a: a['text']),
                 'white space': (request_of('   \n ', 20), lambda a: a['made'] > 0),
                 'emoji': (request_of(f'Repeat exactly: {people}', 30), lambda a: people in a['text']),
                 'stop text': (request_of('Count from 1 to 30, separated by commas.', 90, stop=['17']),
                               lambda a: '16' in a['text'] and '17' not in a['text'] and a['finish'] == 'stop'),
                 'T=1, seed': (request_of('Write one sentence about the sea.', 40, seed=5) | {'temperature': 1},
                               lambda a: a['text'])}
        for name, (request, is_right) in cases.items():
            answer, again = self.asked(request), self.asked(request)
            is_same = answer.get('text') == again.get('text')
            self.row(f'edge: {name}', 'error' not in answer and is_right(answer) and (is_same or not self.same_texts),
                     **answer, again_equal=is_same)

    def images(self):
        shown = random.Random(5).sample(range(10, 100), max(IMAGE_COUNTS))
        drawn = [picture(number_png(number)) for number in shown]
        said = [self.asked(request_of([image, {'type': 'text', 'text': 'Which number is this? The number alone.'}], 8))
                for image in drawn]
        self.row('numbers, each image alone', [answer.get('text', '').strip() for answer in said] == [
            str(number) for number in shown], shown=shown, text=[answer.get('text') for answer in said])
        for count in IMAGE_COUNTS:
            answer = self.asked(request_of(drawn[:count] + [{'type': 'text', 'text': f'These are {count} images with '
                                           'a number each. Read the numbers in order, separated by commas.'}], 120))
            read = [word.strip(' .\n') for word in answer.get('text', '').split(',')]
            self.row(f'{count} images with numbers', read == [str(number) for number in shown[:count]],
                     right=sum(a == str(b) for a, b in zip(read, shown)),
                     taken_for_another=sum(a != str(b) and a in map(str, shown[:count]) for a, b in zip(read, shown)),
                     shown=shown[:count], **answer)

    def verbatim(self, count):
        chance = random.Random(3)
        code = 'def load_table(table):\n' + '\n'.join(
            f'    table[{i}] = mix(0x{chance.getrandbits(32):08x}, {chance.randrange(9999)}, {chance.randrange(99)})'
            for i in range(24))
        answer = self.asked(request_of(
            f'{records("before", count // 2)}\n```python\n{code}\n```\n{records("after", count // 2)}\nCopy the Python '
            'function load_table from the text word for word, in one code block.', 2400))
        text = answer.pop('text', '')
        self.row('a function copied', code in text, **answer)


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument('--port', type=int, default=8080)
    options.add_argument('--parts', default='usadev')
    options.add_argument('--records', type=int, default=19000)
    options.add_argument('--raw', type=argparse.FileType('w'))
    options.add_argument('--same_texts', action='store_true')
    given = options.parse_args()
    if given.same_texts and not set(given.parts) & set(SAME_TEXT_PARTS):
        options.error(f'--same_texts: none of the parts {SAME_TEXT_PARTS} is asked for')
    check = Check(given.port, given.raw, given.same_texts)
    parts = {'u': check.users, 's': check.tails, 'a': check.abort_storm,
             'l': check.late, 'c': check.cached, 'd': check.dropped_again, 'e': check.edges, 'i': check.images,
             'v': lambda: check.verbatim(given.records)}
    for letter in given.parts:
        began = time.perf_counter()
        parts[letter]()
        alive = 'error' not in check.asked(request_of('Hi', 1))
        check.row(f'part {letter} over, the server answers', alive, seconds=round(time.perf_counter() - began, 1))
    return 1 if check.failed else 0


if __name__ == '__main__':
    sys.exit(main())
