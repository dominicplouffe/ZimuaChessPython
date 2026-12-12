"""A scripted fake of the Lichess opening explorer for tests (stdlib only).

FakeExplorer runs a threaded http.server on 127.0.0.1 (random port, or
`host`) serving GET /masters and GET /lichess.  The answer for a move
sequence comes from `responder(db, moves)` (moves: list of UCI strings from
the `play` parameter), which returns a list of move entries -- (uci, games)
tuples or full dicts -- or a ready response dict; default: no moves.

Knobs: `require_token` (answer 401 unless 'Authorization: Bearer <token>';
`auth_403` answers 403 "login required" instead), `rate_limit` (number of
429s still to return), `delay` (s before answering), `malformed` (number of
non-JSON answers still to return), `redirect_to` (answer 302 to that URL),
`trickle_body` / `trickle_headers` (s between body bytes / between header
lines: a server that keeps a connection alive without answering).
Every request is recorded in `requests` as {db, play, query, auth (the
Authorization header or None), time}.
"""

import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeExplorer:
    def __init__(self, responder=None, require_token=None, host="127.0.0.1"):
        self.responder = responder or (lambda db, moves: [])
        self.require_token = require_token
        self.auth_403 = False
        self.rate_limit = 0
        self.delay = 0.0
        self.malformed = 0
        self.redirect_to = None
        self.trickle_body = 0.0
        self.trickle_headers = 0.0
        self.requests = []
        self.lock = threading.Lock()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                srv._handle(self)

        self.httpd = ThreadingHTTPServer((host, 0), Handler)
        self.httpd.daemon_threads = True
        self.url = "http://%s:%d" % (host, self.httpd.server_address[1])
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def plays(self):
        return [r["play"] for r in self.requests]

    @staticmethod
    def entry(uci, games, san=None):
        w = games // 2
        d = games // 4
        return {"uci": uci, "san": san or uci, "white": w, "draws": d,
                "black": games - w - d, "averageRating": 2400}

    def _send(self, h, code, body, ctype="application/json", extra=()):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        try:
            if self.trickle_headers:
                h.wfile.write(b"HTTP/1.1 %d Whatever\r\n" % code)
                for i in range(40):
                    h.wfile.write(b"X-Slow-%d: 1\r\n" % i)
                    h.wfile.flush()
                    time.sleep(self.trickle_headers)
                h.wfile.write(b"Content-Length: %d\r\n\r\n" % len(body))
                h.wfile.write(body)
                return
            h.send_response(code)
            h.send_header("Content-Type", ctype)
            h.send_header("Content-Length", str(len(body)))
            for k, v in extra:
                h.send_header(k, v)
            h.end_headers()
            if self.trickle_body:
                for i in range(len(body)):
                    h.wfile.write(body[i:i + 1])
                    h.wfile.flush()
                    time.sleep(self.trickle_body)
                return
            h.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _handle(self, h):
        u = urllib.parse.urlsplit(h.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(
            u.query, keep_blank_values=True).items()}
        db = u.path.strip("/")
        play = q.get("play", "")
        rec = {"db": db, "play": play, "query": q,
               "auth": h.headers.get("Authorization"), "time": time.time()}
        with self.lock:
            self.requests.append(rec)
            limited = self.rate_limit > 0
            if limited:
                self.rate_limit -= 1
            bad = not limited and self.malformed > 0
            if bad:
                self.malformed -= 1
        if self.delay:
            time.sleep(self.delay)
        if self.redirect_to:
            return self._send(h, 302, b"", extra=[("Location",
                                                   self.redirect_to)])
        if self.require_token and \
                rec["auth"] != "Bearer " + self.require_token:
            if self.auth_403:
                return self._send(h, 403, {"error": "Login required"})
            return self._send(h, 401, {"error": "Unauthorized"})
        if limited:
            return self._send(h, 429, {"error": "Too many requests"})
        if bad:
            return self._send(h, 200, b"{not json", "text/plain")
        if db not in ("masters", "lichess"):
            return self._send(h, 404, {"error": "not found"})
        moves = [m for m in play.split(",") if m]
        ans = self.responder(db, moves)
        if isinstance(ans, dict):
            return self._send(h, 200, ans)
        entries = [self.entry(*m) if isinstance(m, tuple) else m
                   for m in (ans or [])]
        total = sum(e["white"] + e["draws"] + e["black"] for e in entries)
        return self._send(h, 200, {"white": total // 2, "draws": total // 4,
                                   "black": total - total // 2 - total // 4,
                                   "moves": entries, "topGames": [],
                                   "opening": None})
