#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""speed_table.py against a small server on this machine that answers at a known pace: every cell is there, the rates
and the pause are the server's, and an answer without its token counts stops the run. No model, no cards."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import speed_table

TOKEN_SECONDS = 0.002
PAUSE_SECONDS = 0.06
READ_SECONDS = 0.05


class Pace(BaseHTTPRequestHandler):
    made, lock, counts_missing = 0, threading.Lock(), False

    def log_message(self, *_):
        pass

    def do_GET(self):
        with Pace.lock:
            text = "# TYPE %s counter\n%s{model_name=\"pace\"} %d\n" % (
                speed_table.TOKEN_COUNTER, speed_table.TOKEN_COUNTER, Pace.made)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(text.encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["temperature"] == 0 and body["stream"]
        self.send_response(200)
        self.end_headers()
        time.sleep(READ_SECONDS)
        try:
            for index in range(body["max_tokens"]):
                with Pace.lock:
                    Pace.made += 1
                self.event({"choices": [{"delta": {"content": "a "}}]})
                time.sleep(PAUSE_SECONDS if index == 10 else TOKEN_SECONDS)
            usage = {"prompt_tokens": 100, "completion_tokens": body["max_tokens"]}
            self.event({"choices": [], "usage": None if Pace.counts_missing else usage})
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def event(self, record):
        self.wfile.write(b"data: " + json.dumps(record).encode() + b"\n\n")
        self.wfile.flush()


def main():
    http = ThreadingHTTPServer(("127.0.0.1", 0), Pace)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    speed_table.SETTLE_SECONDS, speed_table.WINDOW_SECONDS, speed_table.ARRIVAL_SECONDS = 0.2, 0.5, 0.1
    options = argparse.Namespace(host="127.0.0.1", port=http.server_port, model="pace", key_variable=None)
    table = speed_table.Table(speed_table.Server(options), "x" * 2000000, 5, speed_table.THINKING_OFF)
    table.turn()
    cells = table.cells
    expected = ["cold 60000", "cold 8000", "cold 2000", "one user, story", "one user, code", "one user, prose",
                "2 users, stories", "2 users, code", "3 users, stories", "3 users, code", "4 users, stories",
                "4 users, code", "5 users, stories", "4 writing", "3 beside a cold 60K"]
    assert list(cells) == expected, list(cells)
    assert len(cells["cold 2000"]["values"]) == 2
    assert all(seconds >= READ_SECONDS for seconds in cells["cold 60000"]["first_token_seconds"])
    fastest = 1 / TOKEN_SECONDS
    for name, cell in cells.items():
        users = 1 if name.startswith("one") else int(name.split()[0]) if name[0].isdigit() else 0
        assert users == 0 or 0 < cell["values"][0] <= users * fastest * 1.05, (name, cell["values"])
        if "users" in name:
            assert cell["pause_ms"][0] >= 1000 * PAUSE_SECONDS, (name, cell["pause_ms"])
    assert len(list(table.lines())) == len(expected)
    Pace.counts_missing = True
    try:
        table.one_user()
    except RuntimeError as error:
        assert "token counts" in str(error)
    else:
        raise AssertionError("an answer without its token counts was taken")
    try:
        speed_table.Table(table.server, "x" * 100, 1, {}).cold(2000)
    except RuntimeError as error:
        assert "source text" in str(error)
    else:
        raise AssertionError("a cold prompt was repeated")
    http.shutdown()
    print("speed table client: PASS (%d cells, a missing count and a short source refused)" % len(expected))


if __name__ == "__main__":
    main()
