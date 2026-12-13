#!/usr/bin/env python3
"""Play Zimua on lichess.org as a BOT account (Lichess Bot API client).

Standard library only (Python 3.8+).  The engine runs as a UCI subprocess
(default: ./ziuma.sh, which prefers PyPy), one process per game.

    python3 lichess_bot.py                       # accept challenges, play
    python3 lichess_bot.py --option SyzygyPath=~/syzygy
    python3 lichess_bot.py --challenge someuser --tc 3+2
    python3 lichess_bot.py --matchmaking         # also challenge online bots
    python3 lichess_bot.py --book masters        # opening moves from the
                                                 # Lichess opening explorer
    python3 lichess_bot.py --upgrade             # turn a fresh account
                                                 # into a BOT (irreversible)

The API token is read from LICHESS_API_TOKEN, else from a .env file in the
current directory or next to this script, else from --token-file.  It is
never printed or logged.  See README.md, "Playing on Lichess".

API reference: https://lichess.org/api#tag/Bot
"""

import argparse
import collections
import http.client
import json
import os
import queue
import random
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SERVER = "https://lichess.org"
DEFAULT_ENGINE = os.path.join(REPO_DIR, "ziuma.sh")
USER_AGENT = "zimua-lichess-bot/1.0"
TOKEN_VAR = "LICHESS_API_TOKEN"
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ACTIVE_STATUSES = ("created", "started")
MOVE_RETRY_DELAY = 1.0      # s; re-post after k-th failure waits k * this
MOVE_TRIES_REJECTED = 3     # posts of one move rejected (HTTP 4xx) -> resign
MOVE_TRIES_NETWORK = 6      # posts lost to network errors / 429 -> resign
MATE_SCORE = 30000
DEFAULT_GREETING = "Hi! I'm Zimua, a pure-Python chess engine. Good luck!"
DEFAULT_GOODBYE = "gg"
# Lichess decline reasons (POST /api/challenge/{id}/decline, reason=...)
DECLINE_REASONS = ("generic", "later", "tooFast", "tooSlow", "timeControl",
                   "rated", "casual", "standard", "variant", "noBot",
                   "onlyBot")


# ---------------------------------------------------------------------------
# Token handling (the token is never printed; Log also scrubs it)
# ---------------------------------------------------------------------------

class TokenError(Exception):
    pass


def parse_env_file(path):
    """KEY=VALUE lines; blank lines, '#' comments, 'export ' prefixes and
    matching surrounding quotes are handled."""
    values = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
                value = value[1:value.find(value[0], 1)]
            elif " #" in value:
                value = value.split(" #", 1)[0].rstrip()
            values[key] = value
    return values


def load_token(token_file=None, environ=None, search_dirs=None):
    """Returns (token, where_it_came_from)."""
    environ = os.environ if environ is None else environ
    if token_file:
        path = os.path.expanduser(token_file)
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            raise TokenError("cannot read --token-file %s: %s"
                             % (path, e.strerror))
        token = text.strip()
        if "=" in token:  # also accept a .env-style file
            token = parse_env_file(path).get(TOKEN_VAR, "")
        if not token:
            raise TokenError("--token-file %s holds no token" % path)
        return token, path
    token = environ.get(TOKEN_VAR, "").strip()
    if token:
        return token, "environment variable " + TOKEN_VAR
    if search_dirs is None:
        search_dirs = [os.getcwd(), REPO_DIR]
    seen = set()
    for d in search_dirs:
        path = os.path.join(os.path.abspath(d), ".env")
        if path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        token = parse_env_file(path).get(TOKEN_VAR, "").strip()
        if token:
            return token, path
    raise TokenError(
        "no Lichess API token found. Set %s in the environment or put a "
        "line '%s=lip_...' in a .env file in the current directory or in "
        "%s (or use --token-file). Create the token at "
        "https://lichess.org/account/oauth/token with the 'bot:play' scope "
        "(plus 'challenge:write' for --challenge / --matchmaking)."
        % (TOKEN_VAR, TOKEN_VAR, REPO_DIR))


def mask(token):
    if not token:
        return "<none>"
    return token[:4] + "..." if len(token) > 8 else "****"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class Log:
    def __init__(self, stream=None, path=None, secrets=()):
        self.stream = sys.stdout if stream is None else stream
        self.file = open(path, "a", encoding="utf-8") if path else None
        self.secrets = [s for s in secrets if s]
        self.lock = threading.Lock()

    def add_secret(self, s):
        if s:
            self.secrets.append(s)

    def __call__(self, msg, *args):
        if args:
            msg = msg % args
        for s in self.secrets:
            msg = msg.replace(s, "***")
        line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        with self.lock:
            try:
                self.stream.write(line + "\n")
                self.stream.flush()
            except (OSError, ValueError):
                pass
            if self.file:
                self.file.write(line + "\n")
                self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


# ---------------------------------------------------------------------------
# Lichess HTTP API
# ---------------------------------------------------------------------------

class ApiError(Exception):
    """`retry_after` / `limit_key`: on an HTTP 429, the `ratelimit.seconds`
    and `ratelimit.key` Lichess sends in the body (None when absent)."""

    def __init__(self, status, message, retry_after=None, limit_key=None,
                 body=None):
        Exception.__init__(self, "HTTP %s: %s" % (status, message))
        self.status = status
        self.message = message
        self.retry_after = retry_after
        self.limit_key = limit_key
        self.body = body      # raw response body (429 only, truncated)


def parse_ratelimit(body):
    """-> (seconds, key) from a 429 body {"ratelimit": {"key": ..,
    "seconds": ..}}; (None, None) when it has no usable value."""
    try:
        rl = json.loads(body).get("ratelimit")
    except (ValueError, AttributeError):
        return None, None
    if not isinstance(rl, dict):
        return None, None
    secs, key = rl.get("seconds"), rl.get("key")
    if isinstance(secs, bool) or not isinstance(secs, (int, float)) or \
            secs != secs or secs < 0:
        secs = None
    key = str(key)[:60] if key is not None else None
    return (float(secs) if secs is not None else None), key


def fmt_duration(secs):
    """3725 -> '1h 2m 5s' (whole seconds; '0s' for 0)."""
    secs = int(round(secs))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    parts = [("%dh" % h) if h else "", ("%dm" % m) if m else "",
             ("%ds" % s) if s or not (h or m) else ""]
    return " ".join(p for p in parts if p)


def fmt_ratelimit(e):
    """' (Lichess: limit 'key' resets in 1h 2m 5s = 3725s)', or, when the
    429 carries no `ratelimit.seconds`, what Lichess did send."""
    if getattr(e, "retry_after", None) is None:
        body = " ".join((getattr(e, "body", None) or "").split())
        return " (Lichess sent no ratelimit.seconds; response: %s)" % (
            body or "empty")
    return " (Lichess: limit%s resets in %s = %gs)" % (
        " '%s'" % e.limit_key if e.limit_key else "",
        fmt_duration(e.retry_after), e.retry_after)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The Bot API never redirects; refusing redirects guarantees the token
    is never sent to another host or over plain http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None   # -> urllib raises HTTPError(3xx) -> ApiError


def check_server_url(server):
    """Raises ValueError unless the URL is https (plain http is allowed only
    for loopback hosts, e.g. tests or a local lila instance)."""
    u = urllib.parse.urlsplit(server)
    if u.scheme == "https" and u.hostname:
        return
    if u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1",
                                             "::1"):
        return
    raise ValueError("--server must be an https:// URL (http:// only for "
                     "localhost), got %r" % server)


class Lichess:
    """Thin urllib wrapper.  HTTP 429 -> wait `rate_limit_wait` seconds
    (Lichess asks for a full minute) and retry, except for calls made with
    max_429=0 (moves, hard-stop resigns), which fail fast instead."""

    def __init__(self, server, token, log, rate_limit_wait=60.0,
                 kill_event=None, timeout=30.0, stream_timeout=90.0):
        self.server = server.rstrip("/")
        self.token = token
        self.log = log
        self.rate_limit_wait = rate_limit_wait
        self.kill = kill_event or threading.Event()
        self.timeout = timeout
        self.stream_timeout = stream_timeout
        self.rate_limit_hits = 0
        self.opener = urllib.request.build_opener(_NoRedirect())

    def _open(self, method, path, form=None, stream=False, max_429=5,
              timeout=None):
        url = self.server + path
        data = None
        headers = {"User-Agent": USER_AGENT}
        if method == "POST":
            data = urllib.parse.urlencode(form or {}).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        if stream:
            headers["Accept"] = "application/x-ndjson"
        hits = 0
        while True:
            req = urllib.request.Request(url, data=data, headers=headers,
                                         method=method)
            # never copied to a redirected request
            req.add_unredirected_header("Authorization",
                                        "Bearer " + self.token)
            try:
                return self.opener.open(
                    req, timeout=timeout or (self.stream_timeout if stream
                                             else self.timeout))
            except urllib.error.HTTPError as e:
                try:
                    body = e.read().decode("utf-8", "replace")
                except Exception:
                    body = ""
                if e.code == 429:
                    self._log_429(method, path, e, body)
                if e.code == 429 and hits < max_429:
                    hits += 1
                    self.rate_limit_hits += 1
                    secs, key = parse_ratelimit(body)
                    self.log("rate limited (HTTP 429) on %s %s%s: waiting "
                             "%gs", method, path,
                             fmt_ratelimit(ApiError(429, "", secs, key,
                                                    body[:300])),
                             self.rate_limit_wait)
                    if self.kill.wait(self.rate_limit_wait):
                        raise ApiError(429, "shutting down")
                    continue
                if 300 <= e.code < 400:
                    raise ApiError(e.code, "unexpected redirect refused")
                msg = body.strip()
                try:
                    j = json.loads(body)
                    msg = j.get("error") or j.get("message") or msg
                except (ValueError, AttributeError):
                    pass
                secs, key = parse_ratelimit(body)
                raise ApiError(e.code, str(msg)[:200], secs, key,
                               body[:300] if e.code == 429 else None)

    def _log_429(self, method, path, e, body):
        """Debug: the full HTTP 429 response (status, every header, body),
        so what Lichess says about its limit is in the log."""
        try:
            hdrs = list(e.headers.items()) if e.headers else []
        except Exception:
            hdrs = []
        lines = ["%s: %s" % (k, "<redacted>" if k.lower() == "set-cookie"
                             else v) for k, v in hdrs]
        self.log("429 debug: %s %s -> HTTP %s %s; headers: %s; body: %s",
                 method, path, e.code, getattr(e, "reason", "") or "",
                 " | ".join(lines) or "none",
                 " ".join(body.split())[:1000] or "empty")

    def get_json(self, path, max_429=5):
        with self._open("GET", path, max_429=max_429) as r:
            j = json.loads(r.read().decode("utf-8") or "{}")
        if not isinstance(j, dict):
            raise ValueError("unexpected JSON from %s" % path)
        return j

    def post(self, path, form=None, **kw):
        with self._open("POST", path, form, **kw) as r:
            text = r.read().decode("utf-8", "replace")
        try:
            j = json.loads(text) if text.strip() else {}
        except ValueError:
            return {}
        return j if isinstance(j, dict) else {}

    def stream(self, path, max_429=5, timeout=None, deadline=None):
        """Yields the JSON objects of an NDJSON stream (keep-alive blank
        lines skipped).  Returns when the server closes the stream.
        `timeout`: socket timeout (default stream_timeout); `deadline`: a
        time.time() after which socket.timeout is raised, keep-alives or
        not."""
        r = self._open("GET", path, stream=True, max_429=max_429,
                       timeout=timeout)
        try:
            while not self.kill.is_set():
                if deadline is not None and time.time() > deadline:
                    raise socket.timeout("%s took too long" % path)
                line = r.readline()
                if not line:
                    return
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                if isinstance(ev, dict):   # skip anything malformed
                    yield ev
        finally:
            r.close()

    # endpoints
    def account(self, max_429=5):
        return self.get_json("/api/account", max_429)

    def online_bots(self, nb, max_429=5, timeout=15.0):
        """GET /api/bot/online: NDJSON, one user object per online bot.
        The whole fetch must finish within `timeout` seconds."""
        out = []
        for u in self.stream("/api/bot/online?nb=%d" % nb, max_429,
                             timeout=timeout,
                             deadline=time.time() + timeout):
            out.append(u)
            if len(out) >= nb:
                break
        return out

    def upgrade_to_bot(self):
        return self.post("/api/bot/account/upgrade")

    def accept(self, cid):
        return self.post("/api/challenge/%s/accept" % cid)

    def decline(self, cid, reason):
        return self.post("/api/challenge/%s/decline" % cid,
                         {"reason": reason})

    def challenge(self, username, limit, increment, rated, **kw):
        return self.post("/api/challenge/%s" % urllib.parse.quote(username), {
            "clock.limit": str(limit), "clock.increment": str(increment),
            "rated": "true" if rated else "false", "color": "random",
            "variant": "standard"}, **kw)

    def cancel_challenge(self, cid, quick=False):
        return self.post("/api/challenge/%s/cancel" % urllib.parse.quote(cid),
                         max_429=0, timeout=5 if quick else None)

    def move(self, gid, uci, offering_draw=False):
        # no 60 s sleeps on a 429 here: our clock is running (Game retries)
        path = "/api/bot/game/%s/move/%s" % (gid, uci)
        if offering_draw:
            path += "?offeringDraw=true"
        return self.post(path, max_429=0, timeout=15)

    def chat(self, gid, room, text):
        return self.post("/api/bot/game/%s/chat" % gid,
                         {"room": room, "text": text})

    def abort(self, gid):
        return self.post("/api/bot/game/%s/abort" % gid)

    def resign(self, gid, quick=False):
        if quick:   # hard stop: no 429 back-off, short timeout
            return self.post("/api/bot/game/%s/resign" % gid, max_429=0,
                             timeout=5)
        return self.post("/api/bot/game/%s/resign" % gid)

    def draw(self, gid, accept):
        return self.post("/api/bot/game/%s/draw/%s"
                         % (gid, "yes" if accept else "no"))

    def claim_victory(self, gid):
        return self.post("/api/bot/game/%s/claim-victory" % gid)


NET_ERRORS = (urllib.error.URLError, socket.timeout, ConnectionError,
              OSError, ValueError, http.client.HTTPException)


# ---------------------------------------------------------------------------
# Opening book: the Lichess opening explorer (opt-in, --book)
# ---------------------------------------------------------------------------

DEFAULT_EXPLORER = "https://explorer.lichess.ovh"
OFFICIAL_EXPLORER_HOST = "explorer.lichess.ovh"
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
BOOK_DBS = ("masters", "lichess")
BOOK_SPEEDS = ("ultraBullet", "bullet", "blitz", "rapid", "classical",
               "correspondence")
BOOK_RATINGS = ("0", "1000", "1200", "1400", "1600", "1800", "2000", "2200",
                "2500")
BOOK_MOVES = 12           # moves=N asked from the explorer
BOOK_CACHE_SIZE = 4096    # explorer answers kept per session (LRU)
BOOK_MAX_FAILURES = 3     # consecutive failed lookups -> leave the book
BOOK_MAX_BODY = 1 << 20   # bytes; explorer answers are a few KB
BOOK_MIN_429_PAUSE = 60.0  # s at least after an explorer HTTP 429 (tests
                           # shrink this; users cannot go below)
BOOK_MAX_INFLIGHT = 4     # explorer requests still running after their
                          # caller gave up waiting -> no new ones


def explorer_token_allowed(url):
    """The Lichess token may go only to the official explorer over https
    (default port) or to a loopback test server -- never anywhere else."""
    u = urllib.parse.urlsplit(url)
    try:
        port = u.port
    except ValueError:
        return False
    if u.username is not None or u.password is not None:
        return False
    if u.scheme == "https" and u.hostname == OFFICIAL_EXPLORER_HOST and \
            port in (None, 443):
        return True
    return u.scheme in ("http", "https") and u.hostname in LOOPBACK_HOSTS


class BookUnavailable(Exception):
    """kind: 'paused' (rate-limited back-off), 'disabled' (for the whole
    session, e.g. login needed but no token may be sent), 'error' (this
    lookup failed: timeout, HTTP error, malformed answer)."""

    def __init__(self, kind, message):
        Exception.__init__(self, message)
        self.kind = kind


class _AuthNeeded(Exception):
    pass


class Explorer:
    """GET-only client for the Lichess opening explorer, shared by all games
    of a session.  Requests go out anonymously; only if the explorer
    answers 401 (or 403 asking for a login) is the request repeated with
    the Lichess token -- and only when explorer_token_allowed(server) --
    and from then on every request carries it.  Redirects are refused.
    HTTP 429 pauses all lookups for `rate_limit_wait` seconds, at least
    BOOK_MIN_429_PAUSE (the games use the engine meanwhile).  Answers are
    cached (LRU) by URL.  Each lookup -- including a login retry -- runs on
    a helper thread and the caller waits for it at most `timeout` seconds
    (or the smaller budget it passes), so a slow or trickling explorer
    never holds a game for longer than that."""

    def __init__(self, server, token, log, timeout=2.0, rate_limit_wait=60.0,
                 cache_size=BOOK_CACHE_SIZE, now=time.time):
        self.server = server.rstrip("/")
        self.token = token
        self.log = log
        self.timeout = timeout
        self.rate_limit_wait = rate_limit_wait
        self.cache_size = cache_size
        self.now = now
        self.token_ok = bool(token) and explorer_token_allowed(self.server)
        self.use_token = False
        self.disabled = None          # reason, once disabled for the session
        self.paused_until = 0.0
        self.cache = collections.OrderedDict()
        self.lock = threading.Lock()
        self.requests = 0
        self.cache_hits = 0
        self.inflight = 0
        self.opener = urllib.request.build_opener(_NoRedirect())

    @staticmethod
    def path_for(db, moves, speeds=(), ratings=()):
        q = [("play", ",".join(moves))]
        if db == "lichess":
            q += [("variant", "standard"), ("speeds", ",".join(speeds)),
                  ("ratings", ",".join(ratings))]
        q += [("moves", str(BOOK_MOVES)), ("topGames", "0")]
        if db == "lichess":
            q.append(("recentGames", "0"))
        return "/%s?%s" % (db, urllib.parse.urlencode(q, safe=","))

    def lookup(self, path, budget=None):
        """The explorer's JSON answer (a dict with a 'moves' list) or
        BookUnavailable.  Returns or raises within min(timeout, budget)
        seconds whatever the explorer does."""
        with self.lock:
            if self.disabled:
                raise BookUnavailable("disabled", self.disabled)
            if path in self.cache:
                self.cache.move_to_end(path)
                self.cache_hits += 1
                return self.cache[path]
            if self.now() < self.paused_until:
                raise BookUnavailable("paused", "explorer rate limit "
                                      "back-off")
            if self.inflight >= BOOK_MAX_INFLIGHT:
                raise BookUnavailable("error", "earlier explorer requests "
                                      "still pending")
            self.inflight += 1
            with_token = self.use_token
        wait = self.timeout if budget is None else \
            max(0.0, min(budget, self.timeout))
        box = {}
        done = threading.Event()

        def work():
            try:
                box["data"] = self._fetch(path, with_token)
            except BaseException as e:
                box["err"] = e
            finally:
                with self.lock:
                    self.inflight -= 1
                done.set()

        threading.Thread(target=work, name="explorer", daemon=True).start()
        if not done.wait(wait):
            # the helper thread finishes on its own (socket timeouts); a
            # late answer still lands in the cache
            raise BookUnavailable("error", "explorer answer too slow (no "
                                  "answer within %gs)" % wait)
        if "err" in box:
            raise box["err"]
        return box["data"]

    def _fetch(self, path, with_token):
        try:
            data = self._get(path, with_token)
        except _AuthNeeded:
            if with_token:
                self._disable("the explorer refused our token")
            if not self.token_ok:
                self._disable("the explorer requires a login, and the "
                              "Lichess token is only sent to %s (or a "
                              "localhost test server)" % DEFAULT_EXPLORER)
            try:
                data = self._get(path, True)
            except _AuthNeeded:
                self._disable("the explorer refused our token")
            with self.lock:
                if not self.use_token:
                    self.use_token = True
                    self.log("opening explorer requires a login: sending "
                             "the Lichess token to %s from now on",
                             self.server)
        with self.lock:
            self.cache[path] = data
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return data

    def _disable(self, why):
        with self.lock:
            first = self.disabled is None
            self.disabled = self.disabled or why
        if first:
            self.log("opening book disabled for this session: %s", why)
        raise BookUnavailable("disabled", why)

    def _get(self, path, with_token):
        req = urllib.request.Request(self.server + path, headers={
            "User-Agent": USER_AGENT, "Accept": "application/json"})
        if with_token:
            # never copied to a redirected request (redirects are refused
            # anyway)
            req.add_unredirected_header("Authorization",
                                        "Bearer " + self.token)
        with self.lock:
            self.requests += 1
        deadline = time.time() + self.timeout
        try:
            with self.opener.open(req, timeout=self.timeout) as r:
                chunks, size = [], 0
                while True:
                    # (the caller stopped waiting already; this only ends
                    # the helper thread early.  read1: one recv per call)
                    if time.time() > deadline:
                        raise socket.timeout("explorer answer too slow")
                    c = r.read1(16384)
                    if not c:
                        break
                    size += len(c)
                    if size > BOOK_MAX_BODY:
                        raise ValueError("explorer answer too large")
                    chunks.append(c)
            body = b"".join(chunks)
        except urllib.error.HTTPError as e:
            try:
                text = e.read(4096).decode("utf-8", "replace")
            except Exception:
                text = ""
            if e.code == 401 or (e.code == 403 and "login" in text.lower()):
                raise _AuthNeeded()
            if e.code == 429:
                pause = max(self.rate_limit_wait, BOOK_MIN_429_PAUSE)
                with self.lock:
                    self.paused_until = self.now() + pause
                self.log("opening explorer rate limit (HTTP 429): no book "
                         "lookups for %gs", pause)
                raise BookUnavailable("paused", "HTTP 429")
            if 300 <= e.code < 400:
                raise BookUnavailable("error", "HTTP %d: redirect refused"
                                      % e.code)
            raise BookUnavailable("error", "HTTP %d" % e.code)
        except NET_ERRORS as e:
            raise BookUnavailable("error", "network error: %s" % (
                e if str(e) else type(e).__name__))
        try:
            data = json.loads(body.decode("utf-8"))
        except ValueError:
            raise BookUnavailable("error", "malformed JSON")
        if not isinstance(data, dict) or \
                not isinstance(data.get("moves", []), list):
            raise BookUnavailable("error", "unexpected JSON")
        return data


def book_candidates(data, min_games):
    """[(uci, games)] of the explorer moves played at least min_games
    times, most played first."""
    out = []
    for m in (data or {}).get("moves") or []:
        if not isinstance(m, dict) or not isinstance(m.get("uci"), str):
            continue
        counts = [m.get(k) or 0 for k in ("white", "draws", "black")]
        # whole, non-negative counts only: json.loads gives floats for
        # 1e999 / Infinity (int() of those overflows), and bools are ints
        if not all(isinstance(v, int) and not isinstance(v, bool) and
                   v >= 0 for v in counts):
            continue
        n = sum(counts)
        if n >= max(1, min_games):
            out.append((m["uci"], n))
    out.sort(key=lambda c: -c[1])
    return out


def pick_book_move(cands, how, rng):
    """'best': the most played move; 'weighted': random, with probability
    proportional to the number of games."""
    if not cands:
        return None
    if how == "best":
        return cands[0]
    total = sum(n for _, n in cands)
    x = rng.random() * total
    for c in cands:
        x -= c[1]
        if x < 0:
            return c
    return cands[-1]


# ---------------------------------------------------------------------------
# Minimal board: knows the side to move, the move number, normalises
# king-takes-rook castling ("e1h1") to standard UCI ("e1g1") and can list
# the legal moves (used only to check opening-book moves before posting
# them; for the opponent's moves the server is the referee).
# ---------------------------------------------------------------------------

KNIGHT_STEPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1),
                (-2, 1), (-1, 2))
KING_STEPS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1),
              (1, -1))
ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


class MiniBoard:
    def __init__(self, fen=START_FEN):
        parts = fen.split()
        self.sq = [None] * 64
        rank, file = 7, 0
        for ch in parts[0]:
            if ch == "/":
                rank, file = rank - 1, 0
            elif ch.isdigit():
                file += int(ch)
            else:
                self.sq[rank * 8 + file] = ch
                file += 1
        self.white_to_move = len(parts) < 2 or parts[1] == "w"
        castling = parts[2] if len(parts) > 2 else "-"
        self.castling = "".join(c for c in "KQkq" if c in castling)
        self.ep = parts[3] if len(parts) > 3 else "-"
        try:
            self.fullmove = int(parts[5]) if len(parts) > 5 else 1
        except ValueError:
            self.fullmove = 1

    def copy(self):
        b = MiniBoard.__new__(MiniBoard)
        b.sq = list(self.sq)
        b.white_to_move = self.white_to_move
        b.castling = self.castling
        b.ep = self.ep
        b.fullmove = self.fullmove
        return b

    @staticmethod
    def idx(name):
        return (ord(name[1]) - 49) * 8 + (ord(name[0]) - 97)

    @staticmethod
    def name(i):
        return chr(97 + i % 8) + chr(49 + i // 8)

    def push(self, uci):
        """Applies a move; returns it in standard UCI form."""
        frm, to = self.idx(uci[0:2]), self.idx(uci[2:4])
        if not (0 <= frm < 64 and 0 <= to < 64):
            raise ValueError("bad move %r" % uci)
        promo = uci[4:5]
        piece = self.sq[frm]
        if piece is None:
            raise ValueError("no piece on %s for move %s" % (uci[0:2], uci))
        white = piece.isupper()
        target = self.sq[to]
        self.ep = "-"
        if piece in "Kk" and target == ("R" if white else "r"):
            # king takes own rook = castling; convert to king two squares
            kto = frm - frm % 8 + (6 if to > frm else 2)
            rto = frm - frm % 8 + (5 if to > frm else 3)
            self.sq[frm] = self.sq[to] = None
            self.sq[kto], self.sq[rto] = piece, target
            uci = self.name(frm) + self.name(kto)
        elif piece in "Kk" and abs(to - frm) == 2:
            rfrom = frm - frm % 8 + (7 if to > frm else 0)
            rto = frm - frm % 8 + (5 if to > frm else 3)
            self.sq[rto], self.sq[rfrom] = self.sq[rfrom], None
            self.sq[to], self.sq[frm] = piece, None
        else:
            if piece in "Pp" and frm % 8 != to % 8 and target is None:
                self.sq[to - 8 if white else to + 8] = None  # en passant
            if piece in "Pp" and abs(to - frm) == 16:
                self.ep = self.name((frm + to) // 2)
            self.sq[frm] = None
            self.sq[to] = (promo.upper() if white else promo.lower()) \
                if promo else piece
        if self.castling:
            lost = ""
            if piece == "K":
                lost += "KQ"
            elif piece == "k":
                lost += "kq"
            for s, right in ((0, "Q"), (7, "K"), (56, "q"), (63, "k")):
                if s in (frm, to):
                    lost += right
            self.castling = "".join(c for c in self.castling
                                    if c not in lost)
        if not self.white_to_move:
            self.fullmove += 1
        self.white_to_move = not self.white_to_move
        return uci

    def normalize(self, uci):
        """Standard UCI for a move given in either castling notation."""
        if len(uci) < 4:
            return uci
        frm, to = self.idx(uci[0:2]), self.idx(uci[2:4])
        if not (0 <= frm < 64 and 0 <= to < 64):
            return uci
        piece = self.sq[frm]
        if piece in ("K", "k") and \
                self.sq[to] == ("R" if piece == "K" else "r"):
            return uci[0:2] + self.name(frm - frm % 8 +
                                        (6 if to > frm else 2))
        return uci

    def attacked(self, i, by_white):
        """Is square i attacked by the given side?"""
        f, r = i % 8, i // 8

        def at(ff, rr):
            return self.sq[rr * 8 + ff] if 0 <= ff < 8 and 0 <= rr < 8 \
                else None
        pr = r - 1 if by_white else r + 1
        pawn = "P" if by_white else "p"
        if at(f - 1, pr) == pawn or at(f + 1, pr) == pawn:
            return True
        knight, king = ("N", "K") if by_white else ("n", "k")
        for df, dr in KNIGHT_STEPS:
            if at(f + df, r + dr) == knight:
                return True
        for df, dr in KING_STEPS:
            if at(f + df, r + dr) == king:
                return True
        for dirs, pieces in ((ROOK_DIRS, "RQ"), (BISHOP_DIRS, "BQ")):
            if not by_white:
                pieces = pieces.lower()
            for df, dr in dirs:
                ff, rr = f + df, r + dr
                while 0 <= ff < 8 and 0 <= rr < 8:
                    p = self.sq[rr * 8 + ff]
                    if p is not None:
                        if p in pieces:
                            return True
                        break
                    ff, rr = ff + df, rr + dr
        return False

    def _pseudo_moves(self):
        white = self.white_to_move
        own = str.isupper if white else str.islower
        ep = self.idx(self.ep) if self.ep not in ("-", "") and \
            len(self.ep) == 2 else -1
        out = []
        for i, p in enumerate(self.sq):
            if p is None or not own(p):
                continue
            f, r = i % 8, i // 8
            kind = p.upper()

            def add(j):
                out.append(self.name(i) + self.name(j))
            if kind == "P":
                d = 1 if white else -1
                last = 7 if white else 0
                start = 1 if white else 6

                def add_pawn(j):
                    if j // 8 == last:
                        for q in "qrbn":
                            out.append(self.name(i) + self.name(j) + q)
                    else:
                        add(j)
                one = i + 8 * d
                if 0 <= one < 64 and self.sq[one] is None:
                    add_pawn(one)
                    two = i + 16 * d
                    if r == start and self.sq[two] is None:
                        add(two)
                for df in (-1, 1):
                    ff, rr = f + df, r + d
                    if not (0 <= ff < 8 and 0 <= rr < 8):
                        continue
                    j = rr * 8 + ff
                    t = self.sq[j]
                    if (t is not None and not own(t)) or j == ep:
                        add_pawn(j)
            elif kind in "NK":
                for df, dr in (KNIGHT_STEPS if kind == "N" else KING_STEPS):
                    ff, rr = f + df, r + dr
                    if 0 <= ff < 8 and 0 <= rr < 8:
                        t = self.sq[rr * 8 + ff]
                        if t is None or not own(t):
                            add(rr * 8 + ff)
            else:
                dirs = {"R": ROOK_DIRS, "B": BISHOP_DIRS,
                        "Q": ROOK_DIRS + BISHOP_DIRS}[kind]
                for df, dr in dirs:
                    ff, rr = f + df, r + dr
                    while 0 <= ff < 8 and 0 <= rr < 8:
                        t = self.sq[rr * 8 + ff]
                        if t is None or not own(t):
                            add(rr * 8 + ff)
                        if t is not None:
                            break
                        ff, rr = ff + df, rr + dr
        # castling (standard chess: king on e1/e8, rooks in the corners)
        home = 0 if white else 56
        king, rook = ("K", "R") if white else ("k", "r")
        rights = "".join(c for c in self.castling if c.isupper() == white)
        rights = rights.upper()
        if self.sq[home + 4] == king and \
                not self.attacked(home + 4, not white):
            if "K" in rights and self.sq[home + 7] == rook and \
                    self.sq[home + 5] is None and self.sq[home + 6] is None \
                    and not self.attacked(home + 5, not white):
                out.append(self.name(home + 4) + self.name(home + 6))
            if "Q" in rights and self.sq[home] == rook and \
                    self.sq[home + 1] is None and self.sq[home + 2] is None \
                    and self.sq[home + 3] is None and \
                    not self.attacked(home + 3, not white):
                out.append(self.name(home + 4) + self.name(home + 2))
        return out

    def legal_moves(self):
        """Legal moves in standard UCI (castling as e1g1)."""
        white = self.white_to_move
        king = "K" if white else "k"
        out = []
        for m in self._pseudo_moves():
            b = self.copy()
            b.push(m)
            try:
                k = b.sq.index(king)
            except ValueError:
                return []   # no king: not a real chess position
            if not b.attacked(k, not white):
                out.append(m)
        return out


# ---------------------------------------------------------------------------
# UCI engine subprocess
# ---------------------------------------------------------------------------

class EngineError(Exception):
    pass


def expand_option_value(value):
    if "~" in value:
        return os.pathsep.join(os.path.expanduser(p)
                               for p in value.split(os.pathsep))
    return value


class Engine:
    def __init__(self, cmd, options=None, move_overhead=None, name="engine"):
        self.cmd = cmd if isinstance(cmd, list) else shlex.split(cmd)
        self.options = list(options or [])   # [(name, value)]
        self.move_overhead = move_overhead
        self.name = name
        self.proc = None
        self.lines = None
        self.id_name = None
        self.advertised = {}

    def start(self):
        # Own session / process group: a Ctrl+C in the terminal (SIGINT to
        # the foreground group) must reach only lichess_bot.py, which then
        # finishes the game with the engine still alive.
        if os.name == "posix":
            detach = {"start_new_session": True}
        else:
            detach = {"creationflags": getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        try:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, bufsize=1,
                cwd=REPO_DIR, **detach)
        except OSError as e:
            raise EngineError("cannot start %r: %s" % (" ".join(self.cmd), e))
        self.lines = queue.Queue()

        def reader(pipe, q):
            try:
                for line in pipe:
                    q.put(line.strip())
            except (OSError, ValueError):
                pass
            q.put(None)

        threading.Thread(target=reader, args=(self.proc.stdout, self.lines),
                         daemon=True).start()
        self.send("uci")
        deadline = time.time() + 30
        while True:
            line = self._get(deadline, "uciok")
            if line.startswith("uciok"):
                break
            if line.startswith("id name "):
                self.id_name = line[len("id name "):]
            if line.startswith("option name "):
                opt = line[len("option name "):].split(" type ")[0].strip()
                self.advertised[opt.lower()] = opt
        given = set()
        for key, value in self.options:
            real = self.advertised.get(key.lower())
            if real is None:
                raise EngineError(
                    "engine has no UCI option %r (it offers: %s)"
                    % (key, ", ".join(sorted(self.advertised.values()))))
            given.add(real.lower())
            self.send("setoption name %s value %s"
                      % (real, expand_option_value(value)))
        if self.move_overhead is not None and "moveoverhead" not in given \
                and "moveoverhead" in self.advertised:
            self.send("setoption name %s value %d"
                      % (self.advertised["moveoverhead"], self.move_overhead))
        self.send("isready")
        self.wait_for("readyok", 60)

    def send(self, cmd):
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError, AttributeError) as e:
            raise EngineError("engine pipe closed (%s)" % e)

    def _get(self, deadline, what):
        remain = deadline - time.time()
        if remain <= 0:
            raise EngineError("timeout waiting for %s" % what)
        try:
            line = self.lines.get(timeout=remain)
        except queue.Empty:
            raise EngineError("timeout waiting for %s" % what)
        if line is None:
            code = self.proc.poll() if self.proc else None
            raise EngineError("engine exited (code %s) while waiting for %s"
                              % (code, what))
        return line

    def wait_for(self, token, timeout):
        deadline = time.time() + timeout
        while True:
            line = self._get(deadline, token)
            if line.startswith(token):
                return line

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok", 60)

    @staticmethod
    def parse_info(line, info):
        t = line.split()
        try:
            for key in ("depth", "seldepth", "nodes", "nps", "time"):
                if key in t:
                    info[key] = int(t[t.index(key) + 1])
            if "score" in t:
                i = t.index("score")
                if t[i + 1] == "cp":
                    info["cp"] = int(t[i + 2])
                    info.pop("mate", None)
                elif t[i + 1] == "mate":
                    info["mate"] = int(t[i + 2])
                    info.pop("cp", None)
            if " pv " in line:
                info["pv"] = t[t.index("pv") + 1:]
        except (ValueError, IndexError):
            pass

    def go(self, position, wtime, btime, winc, binc, my_time_ms):
        """Returns (bestmove, info dict).  Raises EngineError on a crash or
        if the engine overruns its own clock by a wide margin."""
        self.send(position)
        self.send("go wtime %d btime %d winc %d binc %d"
                  % (max(1, wtime), max(1, btime), winc, binc))
        info = {}
        start = time.time()
        stop_at = start + max(1, my_time_ms) / 1000.0 + 5
        deadline = stop_at + 10
        stop_sent = False
        while True:
            try:
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                line = ""
            if line is None:
                raise EngineError("engine exited mid-search (code %s)"
                                  % (self.proc.poll(),))
            if line.startswith("info ") and \
                    not line.startswith("info string"):
                self.parse_info(line, info)
            elif line.startswith("bestmove"):
                parts = line.split()
                info["elapsed"] = time.time() - start
                return (parts[1] if len(parts) > 1 else None), info
            now = time.time()
            if not stop_sent and now > stop_at:
                self.send("stop")
                stop_sent = True
            if now > deadline:
                raise EngineError("engine unresponsive (no bestmove)")

    def quit(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
        if self.proc and self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:   # BrokenPipe flushing to a dead engine
                pass


# ---------------------------------------------------------------------------
# Challenge policy
# ---------------------------------------------------------------------------

class Policy:
    def __init__(self, args):
        self.variants = {"standard"}
        if args.allow_from_position:
            self.variants.add("fromPosition")
        self.min_base = args.min_base
        self.max_base = args.max_base
        self.min_inc = args.min_inc
        self.max_inc = args.max_inc
        self.rated = not args.casual_only
        self.casual = not args.rated_only
        self.bots = not args.no_bots
        self.humans = not args.no_humans

    def decline_reason(self, ch):
        """None to accept, else a Lichess decline reason."""
        variant = (ch.get("variant") or {}).get("key", "standard")
        if variant not in self.variants:
            return "standard"
        tc = ch.get("timeControl") or {}
        if tc.get("type") != "clock":
            return "timeControl"
        limit = tc.get("limit") or 0
        inc = tc.get("increment") or 0
        if limit < self.min_base or inc < self.min_inc:
            return "tooFast"
        if limit > self.max_base or inc > self.max_inc:
            return "tooSlow"
        rated = bool(ch.get("rated"))
        if rated and not self.rated:
            return "casual"
        if not rated and not self.casual:
            return "rated"
        is_bot = (ch.get("challenger") or {}).get("title") == "BOT"
        if is_bot and not self.bots:
            return "noBot"
        if not is_bot and not self.humans:
            return "onlyBot"
        return None


def describe_challenge(ch):
    c = ch.get("challenger") or {}
    tc = ch.get("timeControl") or {}
    if tc.get("type") == "clock":
        tcs = "%g+%g" % ((tc.get("limit") or 0) / 60.0,
                         tc.get("increment") or 0)
    else:
        tcs = tc.get("type", "?")
    who = "%s%s (%s)" % ((c.get("title") + " ") if c.get("title") else "",
                         c.get("name") or c.get("id") or "?",
                         c.get("rating", "?"))
    return "%s from %s: %s %s %s, %s" % (
        ch.get("id"), who, (ch.get("variant") or {}).get("key", "standard"),
        tcs, "rated" if ch.get("rated") else "casual",
        ch.get("color", "random"))


# ---------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------

def fmt_score(info):
    if "mate" in info:
        return "mate %+d" % info["mate"]
    if "cp" in info:
        return "%+.2f" % (info["cp"] / 100.0)
    return "?"


def fmt_clock(ms):
    s = max(0, int(ms)) // 1000
    return "%d:%02d" % (s // 60, s % 60)


RESULTS = {"white": "1-0", "black": "0-1"}


class Game(threading.Thread):
    def __init__(self, bot, game_id):
        threading.Thread.__init__(self, name="game-" + game_id, daemon=True)
        self.bot = bot
        self.api = bot.api
        self.log = bot.log
        self.args = bot.args
        self.id = game_id
        self.q = queue.Queue()
        self.engine = None
        self.engine_failed = None     # reason string
        self.color = None             # "white" / "black"
        self.initial_fen = START_FEN
        self.opponent = "?"
        self.opponent_id = None       # lower-case user id (None for AI)
        self.finished = threading.Event()
        self.server_finished = threading.Event()  # gameFinish event seen
        self.moved_ply = None         # ply count at which we last moved
        self.draw_answered_ply = None
        self.draw_wait = None         # (until, state, received_at)
        self.claim_at = None
        self.greeted = False
        self.gave_up = False          # resigned/aborted: stop playing
        self.saw_active = False       # saw the game in progress
        self.latest_ply = -1
        self.last_score = None        # cp, our POV
        self.result = None
        self.last_state = None        # (state, received) of the newest state
        # A move POST that failed or was rejected: we do not know yet
        # whether the server applied it.  Resolved by the next game state
        # (ply advanced -> it went through / game over -> finish) or, if
        # nothing changes, re-posted by _timers.  {ply, move, kind, tries,
        # at, summary}
        self.inflight = None
        # opening book (--book): on for standard games from the initial
        # position until the ply limit, an out-of-book position or
        # BOOK_MAX_FAILURES failed lookups in a row
        self.book_on = False
        self.book_failures = 0
        self.book_low_clock_logged = False
        self.book_moves = 0

    # -- stream reader (own thread; reconnects) --
    def _reader(self):
        delay = 1.0
        failures = 0
        while not self.finished.is_set() and not self.bot.kill.is_set():
            try:
                for ev in self.api.stream("/api/bot/game/stream/" + self.id):
                    self.q.put(("event", ev, time.time()))
                    delay, failures = 1.0, 0
                    if self.finished.is_set():
                        return
                if self.finished.is_set() or self.server_finished.is_set():
                    break
                self.log("[%s] game stream closed, reconnecting", self.id)
            except ApiError as e:
                failures += 1
                self.log("[%s] game stream error: %s", self.id, e)
                if e.status in (400, 401, 403, 404) and failures >= 3:
                    self.q.put(("lost", str(e), time.time()))
                    return
            except NET_ERRORS as e:
                self.log("[%s] game stream network error: %s; reconnecting "
                         "in %gs", self.id, e, delay)
            if self.bot.kill.wait(delay):
                return
            delay = min(delay * 2, 30.0)
        self.q.put(("closed", None, time.time()))

    def run(self):
        try:
            self._run()
        except Exception as e:  # never leave a game hanging silently
            self.log("[%s] internal error: %r -- resigning", self.id, e)
            self._safe(self.api.resign, self.id)
        finally:
            self.finished.set()
            if self.engine:
                self.engine.quit()
            self.bot.game_done(self)

    def _start_engine(self):
        eng = Engine(self.args.engine, self.bot.engine_options,
                     self.args.move_overhead, name="engine")
        try:
            eng.start()
            eng.new_game()
        except EngineError as e:
            eng.quit()
            self.engine_failed = str(e)
            self.log("[%s] engine failed to start: %s", self.id, e)
            return
        self.engine = eng

    def _run(self):
        self._start_engine()
        threading.Thread(target=self._reader, daemon=True,
                         name="stream-" + self.id).start()
        while not self.finished.is_set():
            if self.bot.kill.is_set():
                return
            try:
                kind, ev, received = self.q.get(timeout=0.25)
            except queue.Empty:
                kind = None
            if kind == "event":
                t = ev.get("type")
                if t == "gameFull":
                    self._on_full(ev, received)
                elif t == "gameState":
                    self._on_state(ev, received)
                elif t == "chatLine":
                    user = str(ev.get("username") or "")
                    if user.lower() != self.bot.user_id:
                        self.log("[%s] chat %s/%s: %s", self.id,
                                 ev.get("room"), user,
                                 str(ev.get("text") or "")[:200])
                elif t == "opponentGone":
                    self._on_gone(ev)
            elif kind in ("closed", "lost"):
                self.log("[%s] game stream ended%s", self.id,
                         (": " + ev) if ev else "")
                return
            self._timers()

    def _timers(self):
        now = time.time()
        if self.inflight and now >= self.inflight["at"] and self.q.empty():
            self._retry_move()
        if self.draw_wait and now >= self.draw_wait[0]:
            _, state, received = self.draw_wait
            self.draw_wait = None
            self._on_state(state, received)  # draw not taken: play on
        if self.claim_at is not None and now >= self.claim_at:
            self.claim_at = None
            self.log("[%s] opponent gone: claiming victory", self.id)
            try:
                self.api.claim_victory(self.id)
            except (ApiError,) + NET_ERRORS as e:
                self.log("[%s] claim-victory failed: %s (retrying in 5s)",
                         self.id, e)
                self.claim_at = time.time() + 5

    def _on_full(self, ev, received):
        me = self.bot.user_id
        white = ev.get("white") or {}
        black = ev.get("black") or {}
        self.color = "white" if (white.get("id") or "").lower() == me \
            else "black"
        opp = black if self.color == "white" else white
        self.opponent_id = (opp.get("id") or "").lower() or None
        self.opponent = "%s%s (%s)" % (
            (opp.get("title") + " ") if opp.get("title") else "",
            opp.get("name") or opp.get("id") or opp.get("aiLevel") and
            "lichess AI level %s" % opp.get("aiLevel") or "?",
            opp.get("rating", "?"))
        fen = ev.get("initialFen") or "startpos"
        self.initial_fen = START_FEN if fen == "startpos" else fen
        state = ev.get("state") or {}
        if not self.greeted:
            self.greeted = True
            variant = (ev.get("variant") or {}).get("key", "standard")
            self.book_on = (self.bot.book is not None and
                            self.initial_fen == START_FEN and
                            variant == "standard")
            clock = ev.get("clock") or {}
            tc = ("%g+%g" % (clock.get("initial", 0) / 60000.0,
                             clock.get("increment", 0) / 1000.0)) \
                if clock else ev.get("speed", "?")
            self.log("[%s] game start: Zimua (%s) vs %s, %s %s%s", self.id,
                     self.color, self.opponent, tc,
                     "rated" if ev.get("rated") else "casual",
                     "" if fen == "startpos" else ", from FEN " + fen)
            if state.get("status") in ACTIVE_STATUSES and \
                    not self.args.no_chat and self.args.greeting:
                self._safe(self.api.chat, self.id, "player",
                           self.args.greeting)
        else:
            self.log("[%s] game stream reconnected, re-syncing", self.id)
        self._on_state(state, received)

    def _on_gone(self, ev):
        if ev.get("gone"):
            secs = ev.get("claimWinInSeconds")
            if secs is not None:
                self.log("[%s] opponent gone; can claim win in %ss",
                         self.id, secs)
                self.claim_at = time.time() + max(0, secs)
        else:
            if self.claim_at is not None:
                self.log("[%s] opponent is back", self.id)
            self.claim_at = None

    def _safe(self, fn, *a):
        try:
            fn(*a)
            return True
        except (ApiError,) + NET_ERRORS as e:
            self.log("[%s] %s failed: %s", self.id, fn.__name__, e)
            return False

    def _finish(self, state):
        status = state.get("status")
        winner = state.get("winner")
        self.result = RESULTS.get(winner, "1/2-1/2"
                                  if status in ("draw", "stalemate") or
                                  (status in ("outoftime", "timeout",
                                              "variantEnd") and not winner)
                                  else "*")
        if status in ("aborted", "noStart"):
            self.result = "*"
        outcome = ("won" if winner == self.color else "lost") if winner \
            else ("drew" if self.result == "1/2-1/2" else "no result")
        self.log("[%s] game over: %s (%s) -- Zimua %s as %s vs %s", self.id,
                 self.result, status, outcome, self.color, self.opponent)
        if not self.args.no_chat and self.args.goodbye and \
                self.saw_active and status not in ("aborted", "noStart"):
            self._safe(self.api.chat, self.id, "player", self.args.goodbye)
        self.finished.set()

    def _on_state(self, state, received):
        if self.finished.is_set():
            return
        status = state.get("status", "started")
        if status not in ACTIVE_STATUSES:
            self._finish(state)
            return
        if self.color is None:
            return  # gameState before gameFull: ignore
        self.saw_active = True
        moves = (state.get("moves") or "").split()
        board = MiniBoard(self.initial_fen)
        try:
            moves = [board.push(m) for m in moves]
        except (ValueError, IndexError) as e:
            self.log("[%s] could not replay move list (%s); passing it "
                     "to the engine as is", self.id, e)
            if self.book_on:
                self._leave_book("move list not understood")
        n = len(moves)
        if n < self.latest_ply:
            return  # stale (e.g. a delayed state from before a reconnect)
        self.latest_ply = n
        self.last_state = (state, received)
        if self.inflight and n != self.inflight["ply"]:
            # the position moved on: our move was applied after all
            self.log("%s  (confirmed by game state)",
                     self.inflight["summary"])
            self.inflight = None
        self.draw_wait = None
        we_white = self.color == "white"
        our_turn = board.white_to_move == we_white

        if self.gave_up:
            return
        if self.engine is None:
            self.gave_up = True
            self.log("[%s] no engine (%s): aborting", self.id,
                     self.engine_failed)
            if not self._safe(self.api.abort, self.id):
                self.log("[%s] abort refused: resigning", self.id)
                self._safe(self.api.resign, self.id)
            return

        opp_offers = state.get("bdraw" if we_white else "wdraw")
        if opp_offers and self.draw_answered_ply != n:
            self.draw_answered_ply = n
            # unknown score (book moves have none): decline
            accept = (self.last_score is not None and not self.book_on and
                      board.fullmove > self.args.draw_after_move and
                      abs(self.last_score) <= self.args.draw_accept_cp)
            self.log("[%s] opponent offers a draw at move %d (our last "
                     "score %s): %s", self.id, board.fullmove,
                     "?" if self.last_score is None else
                     "%+d cp" % self.last_score,
                     "accepting" if accept else "declining")
            ok = self._safe(self.api.draw, self.id, accept)
            if accept and ok:
                # give the server a moment to end the game; if the offer
                # was withdrawn meanwhile we simply play on
                self.draw_wait = (time.time() + 3.0, state, received)
                return

        if our_turn and self.moved_ply != n:
            self._play(state, moves, board, received, n)

    def _play(self, state, moves, board, received, n):
        we_white = self.color == "white"
        our_ms = int(state.get("wtime" if we_white else "btime", 60000)) - \
            int((time.time() - received) * 1000)
        book = self._book_move(moves, board, our_ms, n)
        if book is not None:
            move, games = book
            self.last_score = None   # no engine score: draws are declined
            self.book_moves += 1
            summary = ("[%s] %d%s %s  book: %s (%s, %d games, %s)  clock %s"
                       % (self.id, board.fullmove, "." if we_white else
                          "...", move, move, self.args.book, games,
                          self.args.book_pick, fmt_clock(our_ms)))
            self._send_move(move, n, summary)
            return
        # (after a book lookup: its time counts against our clock)
        lag = int((time.time() - received) * 1000)
        wtime = int(state.get("wtime", 60000))
        btime = int(state.get("btime", 60000))
        if we_white:
            wtime = max(1, wtime - lag)
        else:
            btime = max(1, btime - lag)
        winc, binc = int(state.get("winc", 0)), int(state.get("binc", 0))
        if self.initial_fen == START_FEN:
            pos = "position startpos"
        else:
            pos = "position fen " + self.initial_fen
        if moves:
            pos += " moves " + " ".join(moves)
        try:
            move, info = self.engine.go(pos, wtime, btime, winc, binc,
                                        wtime if we_white else btime)
        except EngineError as e:
            self.log("[%s] engine crashed: %s -- resigning", self.id, e)
            self.engine.quit()
            self.engine = None
            self.engine_failed = str(e)
            self.moved_ply = n
            self.gave_up = True
            self._safe(self.api.resign, self.id)
            return
        if not move or move in ("0000", "(none)"):
            self.log("[%s] engine returned no move (%s) -- resigning",
                     self.id, move)
            self.moved_ply = n
            self.gave_up = True
            self._safe(self.api.resign, self.id)
            return
        if "mate" in info:
            m = info["mate"]
            self.last_score = MATE_SCORE - abs(m) if m > 0 \
                else -MATE_SCORE + abs(m)
        elif "cp" in info:
            self.last_score = info["cp"]
        our_ms = wtime if we_white else btime
        summary = ("[%s] %d%s %s  depth %s  score %s  %.2fs  nodes %s  "
                   "clock %s" % (self.id, board.fullmove,
                                 "." if we_white else "...", move,
                                 info.get("depth", "?"), fmt_score(info),
                                 info.get("elapsed", 0.0),
                                 info.get("nodes", "?"), fmt_clock(our_ms)))
        self._send_move(move, n, summary)

    def _send_move(self, move, n, summary):
        # From here on this ply counts as played: never search it again.
        self.moved_ply = n
        err, kind = self._post_move(move)
        if err is None:
            self.log("%s", summary)
            return
        self.log("[%s] move %s not confirmed (%s); waiting for the game "
                 "state", self.id, move, err)
        self.inflight = {"ply": n, "move": move, "kind": kind, "tries": 1,
                         "at": time.time() + MOVE_RETRY_DELAY,
                         "summary": summary}

    def _leave_book(self, why):
        self.book_on = False
        self.log("[%s] leaving the opening book after %d book move(s): %s; "
                 "engine from now on", self.id, self.book_moves, why)

    def _book_failed(self, why):
        self.book_failures += 1
        self.log("[%s] book lookup failed (%s): engine move", self.id, why)
        if self.book_failures >= BOOK_MAX_FAILURES:
            self._leave_book("%d failed lookups in a row"
                             % self.book_failures)

    def _book_move(self, moves, board, our_ms, n):
        """(move, games) from the opening explorer, or None: the engine
        plays this move.  Never raises."""
        if not self.book_on:
            return None
        a = self.args
        if n >= a.book_max_ply:
            self._leave_book("ply limit %d (--book-max-ply)" % a.book_max_ply)
            return None
        if our_ms < a.book_min_clock * 1000:
            if not self.book_low_clock_logged:
                self.book_low_clock_logged = True
                self.log("[%s] clock below %gs: no book lookups while it "
                         "stays that low", self.id, a.book_min_clock)
            return None
        book = self.bot.book
        try:
            # one lookup (login retry included) costs at most
            # --book-timeout and at most a tenth of our remaining clock
            data = book.lookup(Explorer.path_for(
                a.book, moves, a.book_speed_list, a.book_rating_list),
                budget=our_ms / 10000.0)
        except BookUnavailable as e:
            if e.kind == "disabled":
                self._leave_book(str(e))
            elif e.kind == "error":
                self._book_failed(str(e))
            return None   # 'paused': engine until the back-off is over
        except Exception as e:   # never let the book cost a move
            self._book_failed("internal error %r" % e)
            return None
        try:
            pick = pick_book_move(book_candidates(data, a.book_min_games),
                                  a.book_pick, self.bot.book_rng)
        except Exception as e:
            self._book_failed("unusable explorer answer %r" % e)
            return None
        if pick is None:
            self._leave_book("no explorer move with at least %d games"
                             % a.book_min_games)
            return None
        uci, games = pick
        try:
            move = board.normalize(uci)
            legal = move in board.legal_moves()
        except Exception:
            legal = False
        if not legal:
            self._book_failed("explorer move %r is not legal here"
                              % uci[:10])
            return None
        self.book_failures = 0
        return move, games

    def _retry_move(self):
        """The newest game state still shows our turn at the ply of a move
        POST that failed or was rejected (otherwise _on_state would have
        cleared `inflight`), and no event is waiting: post the move again.
        Resign only after several attempts on an unchanged position."""
        f = self.inflight
        if self.finished.is_set() or self.gave_up:
            self.inflight = None
            return
        limit = MOVE_TRIES_REJECTED if f["kind"] == "rejected" \
            else MOVE_TRIES_NETWORK
        if f["tries"] >= limit:
            self.inflight = None
            self.log("[%s] could not play %s (%d attempts, position "
                     "unchanged) -- resigning", self.id, f["move"],
                     f["tries"])
            self.gave_up = True
            self._safe(self.api.resign, self.id)
            return
        f["tries"] += 1
        err, kind = self._post_move(f["move"])
        if err is None:
            self.inflight = None
            self.log("%s", f["summary"])
            return
        self.log("[%s] move %s not confirmed (%s), attempt %d", self.id,
                 f["move"], err, f["tries"])
        f["kind"] = kind
        f["at"] = time.time() + MOVE_RETRY_DELAY * f["tries"]

    def _post_move(self, move):
        """One attempt.  Returns (None, None) on success, else (error,
        kind): kind 'rejected' for an HTTP error (illegal, not our turn,
        game over) or 'retry' for a network error / HTTP 429 (the move may
        or may not have been applied)."""
        try:
            self.api.move(self.id, move)
            return None, None
        except ApiError as e:
            return str(e), ("retry" if e.status == 429 else "rejected")
        except NET_ERRORS as e:
            return "network error: %s" % e, "retry"


# ---------------------------------------------------------------------------
# Matchmaking: challenge other online bots when idle (bots cannot use the
# Lichess lobby / seek pool; they only play through challenges)
# ---------------------------------------------------------------------------

DEFAULT_RATING = 1500     # assumed for a speed without an established rating
MM_POLL = 0.2             # s, matchmaking thread tick
# Etiquette / flood protection (tests shrink these; users cannot go below):
MM_RETRY_GAP = 15.0       # s after a decline/refusal (fixed) or a timeout /
                          # error (doubles per consecutive one)
MM_MAX_GAP = 600.0        # per consecutive failure up to this
MM_MIN_IDLE = 10.0        # floor for --mm-idle (s)
MM_MIN_TIMEOUT = 15.0     # floor for --mm-timeout (s)
MM_MIN_429_PAUSE = 60.0   # s at least after an HTTP 429; doubles on repeats
MM_MAX_429_PAUSE = 3600.0  # cap of that doubling (Lichess: "increase the
                           # backoff duration on repeated 429s")
MM_DAY = 86400.0           # Lichess counts challenges per user and day
MM_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "lichess_bot_mm_state.json")
MM_MAX_SERVER_429_PAUSE = 86400.0   # cap on a Lichess `ratelimit.seconds`
MM_FETCH_TIMEOUT = 15.0   # s for the whole /api/bot/online fetch
MM_UNSURE_WAIT = 30.0     # s to wait for a gameStart for a challenge that
#                           may have been accepted (cancel failed / creation
#                           answer lost)
MM_CANCEL_RETRY = 10.0    # s between retries of a failed cancel
MM_UNSURE_MAX = 600.0     # give up on a challenge we cannot cancel
# Lichess challenge API: clock.limit 0, 15, 30, 45, 60, 90 or a multiple of
# 60 up to 10800 s; clock.increment 0..60 s
LICHESS_LIMITS = (0, 15, 30, 45, 60, 90)
LICHESS_MAX_LIMIT = 10800
LICHESS_MAX_INC = 60


def lichess_clock_ok(limit, inc):
    return (limit in LICHESS_LIMITS or
            (limit % 60 == 0 and 0 < limit <= LICHESS_MAX_LIMIT)) and \
        0 <= inc <= LICHESS_MAX_INC


def speed_of(limit, inc):
    """Lichess speed category from the estimated game duration (s)."""
    est = limit + 40 * inc
    if est < 30:
        return "ultraBullet"
    if est < 180:
        return "bullet"
    if est < 480:
        return "blitz"
    if est < 1500:
        return "rapid"
    return "classical"


def fmt_tc(base, inc):
    return "%g+%d" % (base / 60.0, inc)


def parse_tc_list(text):
    """'3+2,5+3' -> [(180, 2), (300, 3)] (duplicates dropped)."""
    out = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            tc = parse_tc(part)
        except ValueError as e:
            raise ValueError("bad time control %r in --mm-tc: %s" % (part, e))
        if tc not in out:
            out.append(tc)
    if not out:
        raise ValueError("--mm-tc holds no time control")
    return out


def matchmaking_tcs(args, policy):
    """Splits --mm-tc into (usable, rejected): a time control is usable
    only if our own challenge policy would accept the same challenge from a
    bot.  rejected = [((base, inc), reason)]."""
    ok, bad = [], []
    for base, inc in parse_tc_list(args.mm_tc):
        if not lichess_clock_ok(base, inc):
            bad.append(((base, inc), "Lichess only accepts a base of 0, "
                        "15, 30, 45, 60 or 90 s or whole minutes up to 180, "
                        "and an increment of 0-%d s" % LICHESS_MAX_INC))
            continue
        if speed_of(base, inc) == "ultraBullet":
            bad.append(((base, inc), "ultraBullet: bots may not play it"))
            continue
        reason = policy.decline_reason({
            "variant": {"key": "standard"}, "rated": bool(args.mm_rated),
            "timeControl": {"type": "clock", "limit": base,
                            "increment": inc},
            "challenger": {"title": "BOT"}})
        if reason:
            bad.append(((base, inc), reason))
        else:
            ok.append((base, inc))
    return ok, bad


def our_rating(account, speed):
    """(rating, established): established is False (and the rating
    DEFAULT_RATING) when we have no rating or only a provisional one."""
    perf = ((account or {}).get("perfs") or {}).get(speed) or {}
    rating = perf.get("rating")
    if not isinstance(rating, (int, float)) or perf.get("prov") or \
            perf.get("games") == 0:
        return DEFAULT_RATING, False
    return int(rating), True


def mm_candidates(online, speed, lo, hi, exclude):
    """Online bots we may challenge for `speed`: rating in [lo, hi], not
    in `exclude` (lower-case ids/usernames), not closed or marked for a
    ToS violation.  A bot without a rating for that speed counts as a
    provisional DEFAULT_RATING.  Returns [{id, name, rating, prov}]."""
    out = []
    seen = set()
    for u in online:
        if not isinstance(u, dict):
            continue
        uid = str(u.get("id") or u.get("username") or "").lower()
        name = str(u.get("username") or u.get("id") or "")
        if not uid or uid in seen or uid in exclude or \
                name.lower() in exclude:
            continue
        seen.add(uid)
        if u.get("tosViolation") or u.get("disabled") or u.get("closed"):
            continue
        if u.get("title") not in (None, "BOT"):
            continue
        perf = (u.get("perfs") or {}).get(speed) or {}
        rating = perf.get("rating")
        prov = bool(perf.get("prov")) or not isinstance(rating, (int, float))
        if not isinstance(rating, (int, float)):
            rating = DEFAULT_RATING
        if lo <= rating <= hi:
            out.append({"id": uid, "name": name, "rating": int(rating),
                        "prov": prov})
    return out


def pick_candidate(cands, rng):
    """Random choice, weighted 3:1 toward bots with an established
    (non-provisional) rating."""
    return rng.choices(cands, weights=[1 if c["prov"] else 3
                                       for c in cands])[0]


class Matchmaker:
    """Runs in its own thread (never blocks the event loop).  While the bot
    has been idle for --mm-idle seconds it sends ONE challenge at a time to
    a random online bot near our rating, waits up to --mm-timeout for the
    answer and cancels it otherwise.  Events about our challenge come from
    the main loop via on_event(); all shared state is under self.lock and
    no HTTP request is made while holding it.

    A challenge whose cancel failed, or whose creation answer was lost,
    may still be open or may just have been accepted: it is kept in
    `unsure` / `orphan`, counts as busy (no new challenge, a graceful stop
    waits for it) and the cancel is retried until Lichess has forgotten
    it or its gameStart / decline arrives."""

    def __init__(self, bot, tcs, rng=None):
        self.bot = bot
        self.api = bot.api
        self.log = bot.log
        self.args = bot.args
        self.tcs = list(tcs)
        self.rng = rng or random.Random()
        self.lock = threading.Lock()
        self.pending = None       # {id, user, name, rating, tc, sent}
        self.attempting = False   # deciding / posting a challenge
        self.cancelling = 0       # cancel POSTs in flight
        self.unsure = {}          # id -> challenge we could not cancel
        self.orphan = None        # challenge POST without answer: {user,..}
        self.echo = {}            # dest user -> (id, time): own challenges
        self.disabled = False
        self.cooldown = {}        # user id -> time until we leave it alone
        self.last_opponent = None
        self.idle_since = time.time()
        self.next_attempt = 0.0
        self.fails = 0            # consecutive declines / timeouts / errors
        self.hits429 = 0          # consecutive HTTP 429s
        self.posted = []          # times of our challenge POSTs (last day)
        self.capped_day_logged = False
        self.state_file = (self.args.mm_state_file or "").strip()
        if self.state_file.lower() == "none":
            self.state_file = ""
        self.state_loaded = False
        self.capped_logged = False
        self.seen = {}            # challenge id -> event seen before pending
        self.block = {b.strip().lower() for b in
                      (self.args.mm_block or "").split(",") if b.strip()}
        self.sent = 0

    def describe(self):
        a = self.args
        return ("matchmaking on: %s; %s; rating window +/-%d; idle %gs; "
                "answer timeout %gs; decline cooldown %gs; at most %d "
                "challenge(s)/hour, %d/day; %s%s" % (
                    ", ".join("%s (%s)" % (fmt_tc(*tc), speed_of(*tc))
                              for tc in self.tcs),
                    "rated" if a.mm_rated else "casual", a.mm_rating_range,
                    a.mm_idle, a.mm_timeout, a.mm_decline_cooldown,
                    a.mm_max_per_hour, a.mm_max_per_day,
                    "no repeat opponent" if a.mm_avoid_repeat
                    else "repeat opponents allowed",
                    "; blocked: " + ", ".join(sorted(self.block))
                    if self.block else ""))

    # -- state seen by the main loop --
    def busy(self):
        """True while there is something to wait for before exiting: a
        pending challenge, one being posted or cancelled, or one that may
        still be open / accepted.  Fetching the online bots is not busy:
        nothing to clean up yet."""
        with self.lock:
            return self.pending is not None or self.attempting or \
                self.cancelling > 0 or bool(self.unsure) or \
                self.orphan is not None

    def _bot_state(self):
        """(games, answering): games still in the bot (also finished ones
        until game_done), and incoming challenges being answered or
        accepted ones waiting for their gameStart."""
        b = self.bot
        b.busy()   # drops accepted challenges whose gameStart never came
        with b.lock:
            return len(b.games), b.challenges_open + len(b.pending)

    def _declined(self, now=None):
        """A bot said no (declined, or Lichess refused this opponent): that
        says nothing about the next bot, so wait a fixed MM_RETRY_GAP and
        do not grow the back-off.  The bot itself is in cooldown and the
        hourly cap still applies."""
        self.next_attempt = max(self.next_attempt,
                                (now or time.time()) + MM_RETRY_GAP)

    def _failed(self, now=None, at_least=0.0):
        """A challenge went nowhere: back off 15 s, 30 s, 60 s, ... up to
        MM_MAX_GAP until a challenge is accepted."""
        self.fails += 1
        gap = min(MM_RETRY_GAP * 2 ** (self.fails - 1), MM_MAX_GAP)
        self.next_attempt = max(self.next_attempt,
                                (now or time.time()) + max(gap, at_least))

    # -- the day's challenge times, kept across restarts --
    def _load_state(self):
        """Restore the times of our challenges of the last 24 h from
        --mm-state-file (only those of this account): Lichess's daily
        count does not restart with us."""
        self.state_loaded = True
        if not self.state_file:
            return
        try:
            with open(self.state_file, encoding="utf-8") as f:
                st = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            self.log("matchmaking: cannot read %s (%s): daily challenge "
                     "count starts at 0", self.state_file, e)
            return
        if not isinstance(st, dict) or \
                str(st.get("user", "")).lower() != self.bot.user_id:
            return
        now = time.time()
        times = [float(t) for t in st.get("posted") or []
                 if isinstance(t, (int, float)) and
                 not isinstance(t, bool) and 0 <= now - t < MM_DAY]
        self.posted = sorted(times + self.posted)
        if times:
            self.log("matchmaking: %d challenge(s) sent in the last 24h "
                     "restored from %s", len(times), self.state_file)

    def _save_state(self):
        if not self.state_file:
            return
        now = time.time()
        st = {"user": self.bot.user_id,
              "posted": [t for t in self.posted if now - t < MM_DAY]}
        tmp = self.state_file + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f)
            os.replace(tmp, self.state_file)
        except OSError as e:
            self.log("matchmaking: cannot write %s: %s", self.state_file, e)

    def _day_reset_in(self, now, before=None):
        """Seconds until the oldest challenge we sent in the last day (and
        before `before`) is a day old: our estimate of when Lichess's daily
        challenge count (`challenge.create.user`, 200/day) frees up.
        None without such a challenge (e.g. just after a restart)."""
        old = [t for t in self.posted if now - t < MM_DAY and
               (before is None or t < before)]
        return (min(old) + MM_DAY - now) if old else None

    def _pause_429(self, retry_after=None, daily=False, before=None):
        """Pause matchmaking after a 429.  When Lichess says when the limit
        resets (`ratelimit.seconds`), wait exactly that (at least
        MM_MIN_429_PAUSE, at most MM_MAX_SERVER_429_PAUSE); otherwise back
        off 60 s, doubling on repeats up to MM_MAX_429_PAUSE.  `daily`
        (a challenge POST refused without a reset time: the per-day
        challenge count): wait at least until our oldest challenge of the
        last day (sent before `before`) is a day old."""
        self.hits429 += 1
        if retry_after is not None:
            pause = min(max(retry_after, MM_MIN_429_PAUSE),
                        MM_MAX_SERVER_429_PAUSE)
        else:
            pause = min(max(self.args.rate_limit_wait, MM_MIN_429_PAUSE) *
                        2 ** (self.hits429 - 1), MM_MAX_429_PAUSE)
            if daily:
                reset = self._day_reset_in(time.time(), before)
                if reset is not None:
                    pause = max(pause, min(reset, MM_DAY))
        self.next_attempt = max(self.next_attempt, time.time() + pause)
        return pause

    def _wait(self):
        """Pause after 'no suitable opponent' or a failed fetch."""
        return max(self.args.mm_idle, MM_RETRY_GAP)

    # -- thread --
    def run(self):
        while not self.bot.kill.is_set():
            try:
                self.tick()
            except Exception as e:   # never let matchmaking die silently
                self.log("matchmaking: internal error: %r", e)
                self.next_attempt = time.time() + self._wait()
            if self.bot.kill.wait(MM_POLL):
                break

    def tick(self):
        bot = self.bot
        now = time.time()
        self._service_unsure(now)
        with self.lock:
            p = self.pending
            o = self.orphan
            if o and now - o["since"] >= MM_UNSURE_WAIT:
                self.orphan = None
            else:
                o = None
        if o:
            self.log("matchmaking: no trace of the challenge to %s whose "
                     "answer was lost; assuming it was not created",
                     o["name"])
        if p:
            if bot.done_playing():
                self.cancel("stopping")
            elif bot.busy() >= self.args.max_games:
                self.cancel("an incoming challenge took the game slot")
            elif now - p["sent"] >= self.args.mm_timeout:
                self.cancel("not accepted within %gs" % self.args.mm_timeout,
                            cooldown=True)
                self._failed()
            return
        if self.disabled or bot.done_playing():
            return
        games, answering = self._bot_state()
        if games:
            # --mm-idle counts from the end of the last game (or startup);
            # incoming challenges we answer do not restart it
            self.idle_since = now
            return
        if answering:
            return
        with self.lock:
            if self.unsure or self.orphan:
                return
        if not self.state_loaded and bot.user_id:
            self._load_state()
        if now - self.idle_since < self.args.mm_idle or \
                now < self.next_attempt:
            return
        self.posted = [t for t in self.posted if now - t < MM_DAY]
        if len(self.posted) >= self.args.mm_max_per_day:
            self.next_attempt = self.posted[0] + MM_DAY
            if not self.capped_day_logged:
                self.capped_day_logged = True
                wait = self.next_attempt - now
                self.log("matchmaking: %d challenge(s) sent in the last "
                         "24h (--mm-max-per-day; Lichess allows 200/day): "
                         "next one in %.0fs (%s)", len(self.posted), wait,
                         fmt_duration(wait))
            return
        self.capped_day_logged = False
        hour = [t for t in self.posted if now - t < 3600]
        if len(hour) >= self.args.mm_max_per_hour:
            self.next_attempt = hour[0] + 3600
            if not self.capped_logged:
                self.capped_logged = True
                self.log("matchmaking: %d challenge(s) sent in the last "
                         "hour (--mm-max-per-hour): next one in %.0fs",
                         len(hour), self.next_attempt - now)
            return
        self.capped_logged = False
        self._attempt()

    # -- cancelling --
    def _cancel_post(self, cid, quick=False):
        """-> (state, error).  state: 'cancelled'; 'gone' (Lichess does not
        know it any more: maybe it was just accepted or declined); 'retry'
        (429 or network error: it may still be open)."""
        try:
            self.api.cancel_challenge(cid, quick=quick)
            return "cancelled", None
        except ApiError as e:
            if e.status == 429:
                pause = self._pause_429(e.retry_after)
                self.log("matchmaking: rate limited (HTTP 429) cancelling "
                         "%s%s: pausing matchmaking for %s", cid,
                         fmt_ratelimit(e), fmt_duration(pause))
                return "retry", e
            if e.status in (400, 404):
                return "gone", e
            return "retry", e
        except NET_ERRORS as e:
            return "retry", e

    def _unsure_entry(self, p, state, now):
        retry = now + MM_CANCEL_RETRY
        if state == "retry":
            retry = max(retry, self.next_attempt)   # after a 429 pause
        return {"id": p["id"], "user": p["user"], "name": p["name"],
                "since": now, "gone_at": now if state == "gone" else None,
                "retry_at": retry}

    def cancel(self, why, cooldown=False, quick=False):
        with self.lock:
            p, self.pending = self.pending, None
            if not p:
                return
            if cooldown:
                self.cooldown[p["user"]] = \
                    time.time() + self.args.mm_decline_cooldown
            self.cancelling += 1
        state, err = "retry", None
        try:
            state, err = self._cancel_post(p["id"], quick=quick)
        finally:
            now = time.time()
            with self.lock:
                # answered while the cancel was on its way?
                ev = self.seen.pop(p["id"], None)
                if state != "cancelled" and ev is None:
                    self.unsure[p["id"]] = self._unsure_entry(p, state, now)
                self.cancelling -= 1
        if state == "cancelled":
            done = "cancelled"
        elif ev is not None:
            done = "cancel failed (%s); it was %s" % (
                err, "accepted" if ev.get("type") == "gameStart"
                else "answered already")
        elif state == "gone":
            done = ("cancel failed (%s); it may just have been accepted: "
                    "waiting up to %gs for the game" % (err, MM_UNSURE_WAIT))
        else:
            done = "cancel failed (%s); retrying in %.0fs" % (
                err, self.unsure.get(p["id"], {"retry_at": now})["retry_at"]
                - now)
        self.log("matchmaking: challenge %s to %s %s: %s", p["id"], p["name"],
                 why, done)
        self.next_attempt = max(self.next_attempt, now + MM_RETRY_GAP)

    def _service_unsure(self, now):
        with self.lock:
            items = list(self.unsure.values())
        for u in items:
            if self.bot.kill.is_set():
                return
            forget = None
            if u["gone_at"] is not None:
                if now - u["gone_at"] >= MM_UNSURE_WAIT:
                    forget = "no game started"
            elif now - u["since"] >= MM_UNSURE_MAX:
                forget = "could not cancel it for %.0fs; giving up" % (
                    now - u["since"])
            elif now >= u["retry_at"]:
                state, err = self._cancel_post(u["id"])
                now = time.time()
                if state == "cancelled":
                    forget = "cancelled on retry"
                else:
                    with self.lock:
                        if u["id"] in self.unsure:
                            self.unsure[u["id"]] = dict(
                                self._unsure_entry(u, state, now),
                                since=u["since"])
                    if state == "retry":
                        self.log("matchmaking: cancelling challenge %s to "
                                 "%s failed again (%s)", u["id"], u["name"],
                                 err)
            if forget:
                with self.lock:
                    gone = self.unsure.pop(u["id"], None)
                if gone:
                    self.log("matchmaking: challenge %s to %s: %s", u["id"],
                             u["name"], forget)

    def on_game_done(self, game):
        with self.lock:
            if game.opponent_id:
                self.last_opponent = game.opponent_id
        self.idle_since = time.time()

    def on_event(self, ev):
        """Called from the main loop for every event.  Returns True if the
        event was about our matchmaking challenge and needs no further
        handling (gameStart always needs it: the bot starts the game)."""
        t = ev.get("type")
        if t == "challenge":
            self._on_own_challenge(ev.get("challenge"))
            return False
        if t not in ("gameStart", "challengeDeclined", "challengeCanceled"):
            return False
        obj = ev.get("game" if t == "gameStart" else "challenge")
        if not isinstance(obj, dict):
            return False
        cid = obj.get("gameId") or obj.get("id") if t == "gameStart" \
            else obj.get("id")
        if not cid:
            return False
        with self.lock:
            p = self.pending
            u = self.unsure.pop(cid, None)
            if u is None and (p is None or p["id"] != cid):
                if t == "gameStart" and self.orphan and \
                        str(((obj.get("opponent") or {}).get("id")) or
                            "").lower() == self.orphan["user"]:
                    self.orphan = None   # the lost challenge was accepted
                # maybe the answer to a challenge whose POST (or cancel) is
                # still returning: kept for _attempt / cancel
                self.seen[cid] = ev
                while len(self.seen) > 200:
                    self.seen.pop(next(iter(self.seen)))
                return False
            if u is None:
                self.pending = None
            else:
                p = u
            if t == "gameStart":
                self.fails = 0
            else:
                self.cooldown[p["user"]] = \
                    time.time() + self.args.mm_decline_cooldown
        if t == "gameStart":
            self.log("matchmaking: %s accepted our challenge (game %s)",
                     p["name"], cid)
            return False
        if u is None:
            if t == "challengeDeclined":
                self._declined()
            else:
                self._failed()
        if t == "challengeDeclined":
            reason = obj.get("declineReason") or obj.get("declineReasonKey")
            self.log("matchmaking: %s declined our challenge %s%s", p["name"],
                     cid, (" (%s)" % reason) if reason else "")
        else:
            self.log("matchmaking: challenge %s to %s was canceled",
                     cid, p["name"])
        return True

    def _on_own_challenge(self, ch):
        """Lichess echoes the challenges we create: remember them, and adopt
        one whose creation answer we lost so it can be cancelled."""
        if not isinstance(ch, dict):
            return
        challenger = str((ch.get("challenger") or {}).get("id") or "").lower()
        dest = str((ch.get("destUser") or {}).get("id") or "").lower()
        cid = ch.get("id")
        if not cid or not dest or challenger != self.bot.user_id:
            return
        now = time.time()
        with self.lock:
            self.echo[dest] = (cid, now)
            for k in [k for k, (_, t) in self.echo.items() if now - t > 120]:
                del self.echo[k]
            adopted = self._adopt(dest)
        if adopted:
            self.log("matchmaking: found our challenge %s to %s on the event "
                     "stream", adopted["id"], adopted["name"])

    def _adopt(self, dest):
        """Under self.lock: turn the orphan for `dest` into the pending
        challenge if its echo was seen.  Returns the new pending or None."""
        o = self.orphan
        if not o or o["user"] != dest or self.pending is not None:
            return None
        cid, t = self.echo.get(dest, (None, 0))
        if not cid or t < o["since"] - 5:
            return None
        self.orphan = None
        self.bot.outgoing.add(cid)
        self.pending = {"id": cid, "user": o["user"], "name": o["name"],
                        "rating": o["rating"], "tc": o["tc"],
                        "sent": o["since"]}
        return self.pending

    # -- challenging --
    def _attempt(self):
        args, bot = self.args, self.bot
        wait = self._wait()
        try:
            account = self.api.account(max_429=0)
            online = self.api.online_bots(args.mm_max_online, max_429=0,
                                          timeout=MM_FETCH_TIMEOUT)
        except ApiError as e:
            if e.status == 429:
                wait = max(wait, self._pause_429(e.retry_after))
            self.log("matchmaking: cannot fetch online bots: %s%s; next try "
                     "in %gs", e, fmt_ratelimit(e), wait)
            self.next_attempt = max(self.next_attempt, time.time() + wait)
            return
        except NET_ERRORS as e:
            self.log("matchmaking: cannot fetch online bots: %s; next try "
                     "in %gs", e, wait)
            self.next_attempt = time.time() + wait
            return
        now = time.time()
        with self.lock:
            exclude = {u for u, until in self.cooldown.items() if until > now}
            for u in [u for u, until in self.cooldown.items()
                      if until <= now]:
                del self.cooldown[u]
            last = self.last_opponent
        exclude |= self.block
        exclude.add(bot.user_id)
        if args.mm_avoid_repeat and last:
            exclude.add(last)
        tcs = list(self.tcs)
        self.rng.shuffle(tcs)
        windows = []
        for tc in tcs:
            speed = speed_of(*tc)
            rating, established = our_rating(account, speed)
            lo = rating - args.mm_rating_range
            hi = rating + args.mm_rating_range
            windows.append("%s %d-%d%s" % (speed, lo, hi, "" if established
                                           else " (no %s rating of ours: "
                                           "assuming %d)" % (speed, rating)))
            cands = mm_candidates(online, speed, lo, hi, exclude)
            if cands:
                break
        else:
            self.log("matchmaking: no suitable opponent among %d online "
                     "bot(s) (%s); next try in %gs", len(online),
                     "; ".join(windows), wait)
            self.next_attempt = time.time() + wait
            return
        c = pick_candidate(cands, self.rng)
        with self.lock:   # busy from here: a stop waits for the POST
            self.attempting = True
        try:
            if bot.done_playing() or bot.kill.is_set() or \
                    any(self._bot_state()):
                return
            self._post(c, tc)
        finally:
            with self.lock:
                self.attempting = False

    def _post(self, c, tc):
        args, bot = self.args, self.bot
        base, inc = tc
        sent = time.time()
        self.posted.append(sent)
        self._save_state()
        try:
            r = self.api.challenge(c["name"], base, inc, args.mm_rated,
                                   max_429=0)
        except ApiError as e:
            if e.status == 429:
                if e.retry_after is None:
                    # refused by Lichess's limiter itself, which does not
                    # charge a refused request: not part of the day's count
                    if sent in self.posted:
                        self.posted.remove(sent)
                    self._save_state()
                pause = self._pause_429(e.retry_after, daily=True,
                                        before=sent)
                self.log("matchmaking: rate limited (HTTP 429) challenging "
                         "%s%s: pausing matchmaking for %gs (%s)%s",
                         c["name"], fmt_ratelimit(e), pause,
                         fmt_duration(pause),
                         "" if e.retry_after is not None else
                         "; %d challenge(s) counted in the last 24h"
                         % len([t for t in self.posted
                                if sent - t < MM_DAY]))
            elif e.status in (401, 403):
                self.disabled = True
                self.log("matchmaking: Lichess refused to create a challenge "
                         "(%s). Matchmaking needs an API token with the "
                         "challenge:write scope (besides bot:play): create a "
                         "new token at https://lichess.org/account/oauth/"
                         "token. Matchmaking is DISABLED; incoming "
                         "challenges are still accepted.", e)
            elif e.status == 400 and "clock" in str(e).lower():
                # our time control, not the opponent: drop it
                self.tcs = [t for t in self.tcs if t != tc]
                self.log("matchmaking: Lichess rejected the time control "
                         "%s (%s): dropped%s", fmt_tc(base, inc), e,
                         "" if self.tcs else "; no time control left: "
                         "matchmaking is DISABLED")
                if not self.tcs:
                    self.disabled = True
                self._failed()
            elif e.retry_after is not None:
                # that bot has played its 100 bot games today
                # (bot.vsBot.day): leave it alone until Lichess's reset
                wait = min(max(e.retry_after, args.mm_decline_cooldown),
                           MM_MAX_SERVER_429_PAUSE)
                with self.lock:
                    self.cooldown[c["id"]] = time.time() + wait
                self.log("matchmaking: challenge to %s refused: %s%s: not "
                         "challenging it for %s", c["name"], e,
                         fmt_ratelimit(e), fmt_duration(wait))
                self._declined()
            else:
                with self.lock:
                    self.cooldown[c["id"]] = \
                        time.time() + args.mm_decline_cooldown
                self.log("matchmaking: challenge to %s refused: %s",
                         c["name"], e)
                self._declined()
            return
        except NET_ERRORS as e:
            # the challenge may exist on Lichess all the same: leave that bot
            # alone, and wait for its echo on the event stream to cancel it
            with self.lock:
                self.cooldown[c["id"]] = time.time() + args.mm_decline_cooldown
                self.orphan = {"user": c["id"], "name": c["name"],
                               "rating": c["rating"], "tc": tc,
                               "since": sent}
                adopted = self._adopt(c["id"])
            self.log("matchmaking: challenge to %s failed: %s; it may exist "
                     "all the same: %s", c["name"], e,
                     "found it on the event stream (%s)" % adopted["id"]
                     if adopted else "watching the event stream for it")
            self._failed(at_least=args.mm_timeout)
            return
        self.hits429 = 0
        ch = r.get("challenge") if isinstance(r.get("challenge"), dict) \
            else r
        cid = ch.get("id")
        if not cid:
            with self.lock:
                self.cooldown[c["id"]] = time.time() + args.mm_decline_cooldown
            self.log("matchmaking: challenge to %s: no challenge id in the "
                     "answer", c["name"])
            self._failed()
            return
        bot.outgoing.add(cid)   # Lichess echoes it on the event stream
        self.log("matchmaking: challenged %s (%d%s) %s %s [challenge %s; "
                 "%d/%d today]",
                 c["name"], c["rating"], "?" if c["prov"] else "",
                 fmt_tc(base, inc), "rated" if args.mm_rated else "casual",
                 cid, len([t for t in self.posted if sent - t < MM_DAY]),
                 args.mm_max_per_day)
        with self.lock:
            self.sent += 1
            self.pending = {"id": cid, "user": c["id"], "name": c["name"],
                            "rating": c["rating"], "tc": tc,
                            "sent": time.time()}
            early = self.seen.pop(cid, None)
        if early is not None:   # answered before the POST returned
            self.on_event(early)


# ---------------------------------------------------------------------------
# The bot: event stream, challenge handling, game threads
# ---------------------------------------------------------------------------

class Bot:
    def __init__(self, args, api, log, input_func=input):
        self.args = args
        self.api = api
        self.log = log
        self.input = input_func
        self.policy = Policy(args)
        self.engine_options = args.option_pairs
        self.user_id = None
        self.username = None
        self.games = {}
        self.pending = {}        # accepted/sent challenge id -> time
        self.lock = threading.Lock()
        self.events = queue.Queue()
        self.stopping = threading.Event()
        self.kill = api.kill
        self.games_finished = 0
        self.outgoing = set()
        self.hard_stopped = False
        # accept/decline run on a worker thread so that a slow or
        # rate-limited (HTTP 429) answer never delays gameStart handling
        self.challenges = queue.Queue()
        self.challenges_open = 0  # queued or being answered
        self.mm = None            # Matchmaker with --matchmaking
        # opening book (--book): one explorer client (cache, rate-limit
        # back-off, token decision) shared by all games
        self.book = None
        self.book_rng = random.Random()
        if getattr(args, "book", "none") != "none":
            self.book = Explorer(args.explorer_server, api.token, log,
                                 timeout=args.book_timeout,
                                 rate_limit_wait=args.book_rate_limit_wait)

    # -- setup --
    def check_account(self):
        acc = self.api.account()
        self.user_id = (acc.get("id") or "").lower()
        self.username = acc.get("username") or self.user_id
        title = acc.get("title")
        self.log("logged in as %s%s", (title + " ") if title else "",
                 self.username)
        if title == "BOT":
            return True
        if not self.args.upgrade:
            self.log(
                "account %s is not a BOT account. Bot API games need a BOT "
                "account: create a NEW Lichess account that has never played "
                "a game, make a token with the bot:play scope, then run "
                "'lichess_bot.py --upgrade' once (irreversible). Refusing to "
                "play.", self.username)
            return False
        return self.upgrade()

    def upgrade(self):
        self.log("--upgrade: this turns %s into a BOT account. This is "
                 "IRREVERSIBLE, only works for accounts that have never "
                 "played a game, and the account can then no longer play "
                 "as a human.", self.username)
        if not self.args.yes:
            try:
                answer = self.input("Type the username (%s) to confirm: "
                                    % self.username)
            except EOFError:
                answer = ""
            if answer.strip().lower() != self.user_id:
                self.log("confirmation did not match; not upgrading")
                return False
        try:
            self.api.upgrade_to_bot()
        except ApiError as e:
            self.log("upgrade failed: %s", e)
            return False
        acc = self.api.account()
        if acc.get("title") != "BOT":
            self.log("upgrade request accepted but the account is still not "
                     "titled BOT; check https://lichess.org/@/%s",
                     self.username)
            return False
        self.log("account %s is now a BOT account", self.username)
        return True

    def check_engine(self):
        eng = Engine(self.args.engine, self.engine_options,
                     self.args.move_overhead)
        try:
            eng.start()
        except EngineError as e:
            self.log("engine check failed (%s): %s", self.args.engine, e)
            return False
        finally:
            eng.quit()
        self.log("engine OK: %s (%s)%s", eng.id_name or "?", self.args.engine,
                 "; options " + ", ".join("%s=%s" % kv for kv in
                                          self.engine_options)
                 if self.engine_options else "")
        return True

    # -- event stream --
    def _event_reader(self):
        delay = 1.0
        while not self.kill.is_set():
            try:
                for ev in self.api.stream("/api/stream/event"):
                    self.events.put(ev)
                    delay = 1.0
                if self.kill.is_set():
                    return
                self.log("event stream closed, reconnecting in %gs", delay)
            except ApiError as e:
                self.log("event stream error: %s; reconnecting in %gs",
                         e, delay)
                if e.status == 401:
                    self.log("token rejected (401): check the token and its "
                             "bot:play scope")
                    self.events.put({"type": "_fatal"})
                    return
            except NET_ERRORS as e:
                self.log("event stream network error: %s; reconnecting in "
                         "%gs", e, delay)
            if self.kill.wait(delay):
                return
            delay = min(delay * 2, 60.0)

    def busy(self):
        now = time.time()
        with self.lock:
            for cid, t in list(self.pending.items()):
                if now - t > 30:
                    del self.pending[cid]
            active = sum(1 for g in self.games.values()
                         if not g.finished.is_set())
            return active + len(self.pending)

    def _challenge_worker(self):
        while not self.kill.is_set():
            try:
                ch = self.challenges.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.on_challenge(ch)
            except Exception as e:
                self.log("error handling challenge: %r", e)
            finally:
                with self.lock:
                    self.challenges_open -= 1

    def on_event(self, ev):
        t = ev.get("type")
        # before start_game: a gameStart for our matchmaking challenge must
        # clear its pending state before the game counts as busy
        if self.mm and self.mm.on_event(ev):
            return
        if t == "challenge":
            ch = ev.get("challenge")
            if isinstance(ch, dict):
                with self.lock:
                    self.challenges_open += 1
                self.challenges.put(ch)
        elif t == "gameStart":
            g = ev.get("game") or {}
            gid = g.get("gameId") or g.get("id")
            if gid:
                self.start_game(gid)
        elif t == "gameFinish":
            g = ev.get("game") or {}
            gid = g.get("gameId") or g.get("id")
            with self.lock:
                game = self.games.get(gid)
            if game:
                game.server_finished.set()
        elif t == "challengeCanceled":
            ch = ev.get("challenge") or {}
            self.log("challenge %s canceled", ch.get("id"))
            with self.lock:
                self.pending.pop(ch.get("id"), None)
        elif t == "challengeDeclined":
            ch = ev.get("challenge") or {}
            self.log("challenge %s declined%s", ch.get("id"),
                     (" (%s)" % (ch.get("declineReason") or
                                 ch.get("declineReasonKey")))
                     if ch.get("declineReason") or
                     ch.get("declineReasonKey") else "")
            with self.lock:
                self.pending.pop(ch.get("id"), None)

    def on_challenge(self, ch):
        cid = ch.get("id")
        challenger = ((ch.get("challenger") or {}).get("id") or "").lower()
        if challenger == self.user_id or cid in self.outgoing:
            return  # our own outgoing challenge
        desc = describe_challenge(ch)
        reason = self.policy.decline_reason(ch)
        if reason is None and self.stopping.is_set():
            reason = "later"
        if reason is None and self.busy() >= self.args.max_games:
            reason = "later"
        if reason is None:
            with self.lock:   # counted as busy before the POST: no races
                self.pending[cid] = time.time()
            try:
                self.api.accept(cid)
            except (ApiError,) + NET_ERRORS as e:
                with self.lock:
                    self.pending.pop(cid, None)
                self.log("could not accept challenge %s: %s", desc, e)
                return
            with self.lock:   # the 30 s wait for gameStart starts now
                if cid in self.pending:
                    self.pending[cid] = time.time()
            self.log("accepted challenge %s", desc)
            if self.mm and self.busy() >= self.args.max_games:
                # no room for our own outgoing challenge any more
                self.mm.cancel("an incoming challenge was accepted")
        else:
            try:
                self.api.decline(cid, reason)
            except (ApiError,) + NET_ERRORS as e:
                self.log("could not decline challenge %s: %s", desc, e)
                return
            self.log("declined challenge %s -- reason: %s", desc, reason)

    def start_game(self, gid):
        with self.lock:
            self.pending.pop(gid, None)
            if gid in self.games:
                return
            game = Game(self, gid)
            self.games[gid] = game
        game.start()

    def game_done(self, game):
        if self.mm:   # first: the game still counts as busy for it
            self.mm.on_game_done(game)
        with self.lock:
            self.games.pop(game.id, None)
            self.games_finished += 1

    def done_playing(self):
        """Stopping, or --max-total-games reached (the main loop sets
        `stopping` for that a moment later)."""
        if self.stopping.is_set():
            return True
        with self.lock:
            n = self.games_finished
        return bool(self.args.max_total_games and
                    n >= self.args.max_total_games)

    def active_games(self):
        with self.lock:
            return list(self.games.values())

    def send_challenge(self):
        try:
            base, inc = parse_tc(self.args.tc)
        except ValueError as e:
            self.log("bad --tc: %s", e)
            return False
        try:
            r = self.api.challenge(self.args.challenge, base, inc,
                                   self.args.rated)
        except (ApiError,) + NET_ERRORS as e:
            self.log("challenge to %s failed: %s", self.args.challenge, e)
            return False
        ch = r.get("challenge") or r
        cid = ch.get("id")
        if cid:
            self.outgoing.add(cid)
            with self.lock:
                self.pending[cid] = time.time() + 60  # allow 90 s to answer
        self.log("challenged %s: %g+%d %s (challenge %s)", self.args.challenge,
                 base / 60.0, inc, "rated" if self.args.rated else "casual",
                 cid or "?")
        return True

    # -- shutdown --
    def request_stop(self, hard=False):
        if hard:
            self.hard_stopped = True
            if self.mm:
                self.mm.cancel("hard stop", quick=True)
            for g in self.active_games():
                if g.color and not g.finished.is_set():
                    self.log("[%s] resigning (hard stop)", g.id)
                    try:
                        self.api.resign(g.id, quick=True)
                    except (ApiError,) + NET_ERRORS:
                        pass
            self.kill.set()
        self.stopping.set()

    def setup_matchmaking(self):
        """Validates the --mm-* flags; returns False to refuse to start."""
        a = self.args
        if a.no_bots:
            self.log("error: --matchmaking challenges bots, but --no-bots "
                     "makes us decline games against bots")
            return False
        for name in ("mm_idle", "mm_timeout", "mm_decline_cooldown",
                     "mm_rating_range"):
            if getattr(a, name) < 0:
                self.log("error: --%s must not be negative",
                         name.replace("_", "-"))
                return False
        if a.mm_max_online < 1 or a.mm_max_per_hour < 1 or \
                a.mm_max_per_day < 1:
            self.log("error: --mm-max-online, --mm-max-per-hour and "
                     "--mm-max-per-day must be at least 1")
            return False
        for name, floor in (("mm_idle", MM_MIN_IDLE),
                            ("mm_timeout", MM_MIN_TIMEOUT)):
            if getattr(a, name) < floor:
                self.log("matchmaking: --%s %g raised to %g s (the minimum: "
                         "do not flood Lichess or other bots)",
                         name.replace("_", "-"), getattr(a, name), floor)
                setattr(a, name, floor)
        try:
            ok, bad = matchmaking_tcs(a, self.policy)
        except ValueError as e:
            self.log("error: %s", e)
            return False
        for tc, reason in bad:
            self.log("matchmaking: ignoring %s %s from --mm-tc: %s",
                     fmt_tc(*tc), "rated" if a.mm_rated else "casual",
                     reason if reason.startswith(("Lichess", "ultraBullet"))
                     else "our own challenge policy would decline it (%s)"
                     % reason)
        if not ok:
            self.log("error: none of the --mm-tc time controls (%s) is "
                     "valid on Lichess and accepted by our own challenge "
                     "policy (--min-base/--max-base/--min-inc/--max-inc/"
                     "--rated-only/--casual-only); refusing to start",
                     a.mm_tc)
            return False
        self.mm = Matchmaker(self, ok)
        return True

    def run(self):
        """Returns a process exit code."""
        if self.args.matchmaking and not self.setup_matchmaking():
            return 2
        try:
            if not self.check_account():
                return 2
        except ApiError as e:
            self.log("account check failed: %s%s", e,
                     " (bad or revoked token?)" if e.status == 401 else "")
            return 2
        except NET_ERRORS as e:
            self.log("cannot reach %s: %s", self.api.server, e)
            return 2
        if self.args.upgrade_only:
            return 0
        if not self.args.no_engine_check and not self.check_engine():
            return 3
        self.log("policy: %s; clock %g-%gs base, increment %g-%gs; %s; %s; "
                 "max %d concurrent game(s)",
                 "+".join(sorted(self.policy.variants)),
                 self.policy.min_base, self.policy.max_base,
                 self.policy.min_inc, self.policy.max_inc,
                 "rated+casual" if self.policy.rated and self.policy.casual
                 else ("rated only" if self.policy.rated else "casual only"),
                 "humans+bots" if self.policy.humans and self.policy.bots
                 else ("bots only" if self.policy.bots else "humans only"),
                 self.args.max_games)
        if self.book:
            a = self.args
            self.log("opening book: %s database via %s%s; until ply %d, "
                     "moves with >= %d games, %s pick, %gs timeout",
                     a.book, self.book.server,
                     " (speeds %s, ratings %s)" % (",".join(
                         a.book_speed_list), ",".join(a.book_rating_list))
                     if a.book == "lichess" else "", a.book_max_ply,
                     a.book_min_games, a.book_pick, a.book_timeout)
        threading.Thread(target=self._event_reader, daemon=True,
                         name="events").start()
        threading.Thread(target=self._challenge_worker, daemon=True,
                         name="challenges").start()
        if self.args.challenge:
            self.send_challenge()
        if self.mm:
            self.log("%s", self.mm.describe())
            threading.Thread(target=self.mm.run, daemon=True,
                             name="matchmaking").start()
        self.log("waiting for challenges (Ctrl+C: finish games and exit; "
                 "twice: resign and exit)")
        logged_wait = False
        while not self.kill.is_set():
            try:
                ev = self.events.get(timeout=0.2)
            except queue.Empty:
                ev = None
            if ev is not None:
                if ev.get("type") == "_fatal":
                    self.request_stop(hard=True)
                    return 2
                try:
                    self.on_event(ev)
                except Exception as e:   # never let one event kill the loop
                    self.log("error handling event %s: %r",
                             str(ev.get("type"))[:40], e)
            if self.args.max_total_games and \
                    self.games_finished >= self.args.max_total_games and \
                    not self.stopping.is_set():
                self.log("played %d game(s): stopping",
                         self.games_finished)
                self.stopping.set()
            if self.stopping.is_set() and not self.active_games():
                # also wait for accepted challenges whose gameStart has not
                # arrived yet (busy() drops them after 30 s) and for
                # challenges still being answered
                with self.lock:
                    answering = self.challenges_open
                waiting = self.busy() + answering + \
                    (1 if self.mm and self.mm.busy() else 0)
                if waiting:
                    if not logged_wait:
                        logged_wait = True
                        self.log("stopping: waiting for %d accepted or "
                                 "pending challenge(s)", waiting)
                    continue
                self.log("no games in progress: exiting")
                self.kill.set()
                break
        for g in self.active_games():
            g.join(timeout=2)
        return 130 if self.hard_stopped else 0


def parse_tc(tc):
    """'3+2' -> (180, 2): base in minutes (as on Lichess), increment in s."""
    if not tc or "+" not in tc:
        raise ValueError("expected BASE+INC, e.g. 3+2 (minutes+seconds)")
    a, b = tc.split("+", 1)
    base = int(round(float(a) * 60))
    inc = int(b)
    if base < 0 or inc < 0:
        raise ValueError("negative time control")
    return base, inc


def parse_options(entries):
    out = []
    for e in entries or []:
        if "=" not in e:
            raise ValueError("--option expects NAME=VALUE, got %r" % e)
        k, v = e.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def check_book_args(args):
    """Validates the --book* flags; sets book_speed_list/rating_list."""
    def items(text, allowed, flag):
        out = [x.strip() for x in text.split(",") if x.strip()]
        bad = [x for x in out if x not in allowed]
        if bad or not out:
            raise ValueError("%s: %s (allowed: %s)" % (
                flag, ", ".join(bad) or "empty", ",".join(allowed)))
        return out
    args.book_speed_list = items(args.book_speeds, BOOK_SPEEDS,
                                 "--book-speeds")
    args.book_rating_list = items(args.book_ratings, BOOK_RATINGS,
                                  "--book-ratings")
    if args.book_max_ply < 0 or args.book_min_games < 0 or \
            args.book_min_clock < 0 or args.book_rate_limit_wait < 0:
        raise ValueError("--book-* values must not be negative")
    if not args.book_timeout > 0:
        raise ValueError("--book-timeout must be positive")
    u = urllib.parse.urlsplit(args.explorer_server)
    if not ((u.scheme == "https" and u.hostname) or
            (u.scheme == "http" and u.hostname in LOOPBACK_HOSTS)):
        raise ValueError("--explorer-server must be an https:// URL "
                         "(http:// only for localhost), got %r"
                         % args.explorer_server)


def build_parser():
    p = argparse.ArgumentParser(
        prog="lichess_bot.py",
        description="Play Zimua on lichess.org through the Bot API. "
        "Needs a BOT account and an API token with the bot:play scope in "
        "LICHESS_API_TOKEN (or a .env file).",
        epilog="Ctrl+C once: decline new challenges, finish running games, "
        "exit. Twice: resign running games and exit at once.")
    g = p.add_argument_group("connection")
    g.add_argument("--server", default=DEFAULT_SERVER,
                   help="API base URL (default %(default)s)")
    g.add_argument("--token-file", metavar="PATH",
                   help="read the token from this file (plain token or "
                   "KEY=VALUE .env format) instead of LICHESS_API_TOKEN/.env")
    g.add_argument("--upgrade", action="store_true",
                   help="upgrade the account to a BOT account if it is not "
                   "one yet (IRREVERSIBLE; asks you to type the username)")
    g.add_argument("--upgrade-only", action="store_true",
                   help="check/upgrade the account, then exit")
    g.add_argument("--yes", action="store_true",
                   help="skip the --upgrade confirmation prompt")
    g = p.add_argument_group("engine")
    g.add_argument("--engine", default=DEFAULT_ENGINE, metavar="CMD",
                   help="UCI engine command (default: ziuma.sh in the repo; "
                   "runs with the repo as working directory)")
    g.add_argument("--option", action="append", default=[],
                   metavar="NAME=VALUE",
                   help="UCI option, repeatable, e.g. SyzygyPath=~/syzygy "
                   "(checked against the engine's advertised options)")
    g.add_argument("--move-overhead", type=int, default=300, metavar="MS",
                   help="MoveOverhead sent to the engine if it has that "
                   "option and --option does not set it (network latency "
                   "safety margin; default %(default)s ms)")
    g.add_argument("--no-engine-check", action="store_true",
                   help="skip starting the engine once at startup")
    g = p.add_argument_group("challenge policy")
    g.add_argument("--min-base", type=float, default=30, metavar="SEC",
                   help="minimum base time in seconds (default %(default)s)")
    g.add_argument("--max-base", type=float, default=1800, metavar="SEC",
                   help="maximum base time in seconds (default %(default)s)")
    g.add_argument("--min-inc", type=float, default=0, metavar="SEC",
                   help="minimum increment in seconds (default %(default)s)")
    g.add_argument("--max-inc", type=float, default=30, metavar="SEC",
                   help="maximum increment in seconds (default %(default)s)")
    g.add_argument("--allow-from-position", action="store_true",
                   help="also accept 'From Position' (custom FEN) games")
    r = g.add_mutually_exclusive_group()
    r.add_argument("--rated-only", action="store_true",
                   help="decline casual challenges")
    r.add_argument("--casual-only", action="store_true",
                   help="decline rated challenges")
    b = g.add_mutually_exclusive_group()
    b.add_argument("--no-bots", action="store_true",
                   help="decline challenges from BOT accounts")
    b.add_argument("--no-humans", action="store_true",
                   help="decline challenges from human accounts")
    g.add_argument("--max-games", type=int, default=1, metavar="N",
                   help="concurrent games (default %(default)s: Zimua uses "
                   "a full CPU core per game)")
    g.add_argument("--max-total-games", type=int, default=0, metavar="N",
                   help="exit after N games (default 0 = run forever)")
    g = p.add_argument_group("in-game behaviour")
    g.add_argument("--draw-accept-cp", type=int, default=15, metavar="CP",
                   help="accept a draw offer if our last score is within "
                   "+/-CP centipawns (default %(default)s)...")
    g.add_argument("--draw-after-move", type=int, default=40, metavar="N",
                   help="...and the game is past move N (default "
                   "%(default)s); otherwise decline")
    g.add_argument("--greeting", default=DEFAULT_GREETING,
                   help="chat message at game start ('' for none)")
    g.add_argument("--goodbye", default=DEFAULT_GOODBYE,
                   help="chat message at game end (default %(default)r)")
    g.add_argument("--no-chat", action="store_true",
                   help="never write in the game chat")
    g = p.add_argument_group(
        "opening book (optional)",
        "Play the first moves from the Lichess opening explorer instead of "
        "searching. Only for standard games from the initial position; any "
        "explorer problem (timeout, error, rate limit, illegal move) just "
        "means the engine plays that move.")
    g.add_argument("--book", choices=("none",) + BOOK_DBS, default="none",
                   help="explorer database: masters (OTB master games) or "
                   "lichess (Lichess games, see --book-speeds/"
                   "--book-ratings); default %(default)s = no book")
    g.add_argument("--book-max-ply", type=int, default=20, metavar="N",
                   help="use the book only while fewer than N plies have "
                   "been played (default %(default)s)")
    g.add_argument("--book-min-games", type=int, default=50, metavar="N",
                   help="ignore explorer moves played fewer than N times; "
                   "if no move is left, the game leaves the book (default "
                   "%(default)s)")
    g.add_argument("--book-pick", choices=("weighted", "best"),
                   default="weighted",
                   help="weighted: random move, probability proportional "
                   "to its number of games; best: the most played move "
                   "(default %(default)s)")
    g.add_argument("--book-speeds", default="blitz,rapid,classical",
                   metavar="LIST",
                   help="--book lichess: game speeds (default %(default)s; "
                   "from " + ",".join(BOOK_SPEEDS) + ")")
    g.add_argument("--book-ratings", default="2000,2200,2500",
                   metavar="LIST",
                   help="--book lichess: rating groups (default "
                   "%(default)s; from " + ",".join(BOOK_RATINGS) + ")")
    g.add_argument("--book-timeout", type=float, default=2.0, metavar="SEC",
                   help="longest wait for one explorer lookup, login "
                   "retry included (default %(default)s s; at most a tenth "
                   "of our clock); after 3 failed lookups in a row the game "
                   "leaves the book")
    g.add_argument("--book-min-clock", type=float, default=20.0,
                   metavar="SEC",
                   help="no book lookups while our clock is below SEC "
                   "(default %(default)s)")
    g.add_argument("--explorer-server", default=DEFAULT_EXPLORER,
                   metavar="URL",
                   help="opening explorer base URL (default %(default)s). "
                   "The Lichess token is sent only if the explorer asks for "
                   "a login, and only to the official explorer or a "
                   "localhost server")
    # test hook: pause after an explorer HTTP 429 (default 60 s; never
    # below BOOK_MIN_429_PAUSE)
    g.add_argument("--book-rate-limit-wait", type=float, default=60.0,
                   help=argparse.SUPPRESS)
    g = p.add_argument_group("outgoing challenge (optional)")
    g.add_argument("--challenge", metavar="USERNAME",
                   help="send one challenge to USERNAME at startup (token "
                   "needs the challenge:write scope)")
    g.add_argument("--tc", default="3+2", metavar="BASE+INC",
                   help="time control for --challenge: minutes+seconds, "
                   "e.g. 3+2 or 0.5+0 (default %(default)s)")
    g.add_argument("--rated", action="store_true",
                   help="make the --challenge rated (default casual)")
    g = p.add_argument_group(
        "matchmaking (optional)",
        "Bots cannot join the Lichess lobby/seek pool; with --matchmaking "
        "the bot challenges other online bots itself while it is idle. One "
        "challenge at a time; the token needs the challenge:write scope.")
    g.add_argument("--matchmaking", action="store_true",
                   help="challenge online bots when idle (default off)")
    g.add_argument("--mm-tc", default="3+2,5+3", metavar="LIST",
                   help="comma-separated time controls, minutes+seconds; "
                   "each challenge picks one at random (default "
                   "%(default)s). Ones our own policy would decline are "
                   "dropped; none left = refuse to start")
    g.add_argument("--mm-rated", action="store_true",
                   help="send rated challenges (default casual)")
    g.add_argument("--mm-rating-range", type=int, default=300, metavar="N",
                   help="only challenge bots rated within +/-N of our "
                   "rating for that speed (1500 if we have no established "
                   "rating; default %(default)s)")
    g.add_argument("--mm-idle", type=float, default=60, metavar="SEC",
                   help="idle time after startup or the last game before "
                   "challenging (default %(default)s, minimum 10)")
    g.add_argument("--mm-timeout", type=float, default=60, metavar="SEC",
                   help="cancel a challenge not accepted within SEC "
                   "(default %(default)s, minimum 15)")
    g.add_argument("--mm-decline-cooldown", type=float, default=3600,
                   metavar="SEC",
                   help="leave a bot alone this long after it declined or "
                   "ignored our challenge (default %(default)s)")
    r = g.add_mutually_exclusive_group()
    r.add_argument("--mm-avoid-repeat", dest="mm_avoid_repeat",
                   action="store_true", default=True,
                   help="never challenge the previous game's opponent "
                   "(default)")
    r.add_argument("--mm-allow-repeat", dest="mm_avoid_repeat",
                   action="store_false",
                   help="allow challenging the previous opponent again")
    g.add_argument("--mm-block", default="", metavar="LIST",
                   help="comma-separated usernames never to challenge "
                   "(case-insensitive)")
    g.add_argument("--mm-max-online", type=int, default=200, metavar="N",
                   help="how many online bots to fetch (default "
                   "%(default)s)")
    g.add_argument("--mm-max-per-hour", type=int, default=20, metavar="N",
                   help="send at most N matchmaking challenges per hour "
                   "(default %(default)s)")
    g.add_argument("--mm-state-file", default=MM_STATE_FILE, metavar="PATH",
                   help="where the times of the last 24h's matchmaking "
                   "challenges are kept, so --mm-max-per-day survives a "
                   "restart (default: lichess_bot_mm_state.json next to "
                   "this script; 'none' = memory only)")
    g.add_argument("--mm-max-per-day", type=int, default=180, metavar="N",
                   help="send at most N matchmaking challenges in any 24h "
                   "(default %(default)s; Lichess allows 200 a day and "
                   "answers more with HTTP 429)")
    g = p.add_argument_group("logging")
    g.add_argument("--log-file", metavar="PATH",
                   help="also append the log to this file")
    # test hook: shorter wait after HTTP 429 (Lichess asks for 60 s)
    p.add_argument("--rate-limit-wait", type=float, default=60.0,
                   help=argparse.SUPPRESS)
    return p


def main(argv=None, environ=None, stdout=None, input_func=input,
         install_signals=True, on_bot=None):
    args = build_parser().parse_args(argv)
    log = Log(stdout, args.log_file)
    try:
        args.option_pairs = parse_options(args.option)
    except ValueError as e:
        log("error: %s", e)
        return 2
    if args.upgrade_only:
        args.upgrade = True
    try:
        check_server_url(args.server)
        check_book_args(args)
    except ValueError as e:
        log("error: %s", e)
        return 2
    try:
        token, source = load_token(args.token_file, environ)
    except TokenError as e:
        log("error: %s", e)
        return 2
    log.add_secret(token)
    log("token loaded from %s (%s)", source, mask(token))
    api = Lichess(args.server, token, log, args.rate_limit_wait)
    bot = Bot(args, api, log, input_func)
    if on_bot:
        on_bot(bot)
    if install_signals:
        presses = [0]

        def handler(signum, frame):
            presses[0] += 1
            if presses[0] == 1:
                log("stop requested: declining new challenges, finishing "
                    "%d running game(s); press Ctrl+C again to resign and "
                    "quit", len(bot.active_games()))
                bot.request_stop()
            else:
                log("second stop request: resigning and quitting")
                bot.request_stop(hard=True)

        signal.signal(signal.SIGINT, handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, handler)
    try:
        return bot.run()
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
