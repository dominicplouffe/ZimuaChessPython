"""A scripted fake of the Lichess Bot API for tests (stdlib only).

FakeLichess runs a threaded http.server on 127.0.0.1 (random port).  It
serves the account, the event stream and per-game streams, referees the
bot's moves (turn + legality via tests_support.chessutil), plays the
opponent (first legal move) and records every request in `requests`.
Protocol violations (move out of turn, illegal move, bad auth) go to
`errors`.

Matchmaking: `online_bots` is the list served by /api/bot/online;
`mm_outcomes` scripts what a challenged bot does (by lower-case username):
("accept", {FakeGame kwargs}) -> gameStart and a game, ("decline", reason)
-> challengeDeclined event, "ignore" -> nothing (the bot must cancel),
("vsbot_limit", seconds) -> HTTP 400 with a bot.vsBot.day `ratelimit`.
Challenges to users not in `mm_outcomes` get the old canned answer.
Without "challenge:write" in `scopes`, creating a challenge returns 403.
Failure knobs: `mm_start_delay` (accepted -> gameStart delay, event-stream
latency), `mm_drop_create` (users whose challenge is created and echoed but
the POST gets no response), `online_stall` (s of keep-alive lines before
/api/bot/online sends anything), `bad_clock_limits` (clock.limit values
answered with HTTP 400 like Lichess's form validation).
"""

import json
import queue
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tests_support.chessutil import legal_moves, START_FEN


class FakeGame:
    def __init__(self, gid, bot_color="white", initial_fen="startpos",
                 end_ply=10, end_status="resign", opponent_delay=0.01,
                 draw_offer_at=None, gone_at=None, disconnect_at=(),
                 opponent_title=None, clock=(60000, 1000), rated=False,
                 drop_response_at=(), move_429=0, opp_resign_at=None,
                 opponent_id="opponent"):
        self.id = gid
        self.opponent_id = opponent_id
        self.bot_color = bot_color
        self.initial_fen = initial_fen
        self.end_ply = end_ply
        self.end_status = end_status
        self.opponent_delay = opponent_delay   # None: opponent never moves
        self.draw_offer_at = draw_offer_at
        self.gone_at = gone_at
        self.disconnect_at = set(disconnect_at)
        self.opponent_title = opponent_title
        self.clock = clock
        self.rated = rated
        # bot moves reaching these plies are applied, but the HTTP
        # connection is closed without a response (lost response)
        self.drop_response_at = set(drop_response_at)
        self.move_429 = move_429            # answer this many move POSTs 429
        # the opponent resigns 0.2 s after reaching this ply (bot thinking)
        self.opp_resign_at = opp_resign_at
        self.moves = []
        self.status = "started"
        self.winner = None
        self.opp_draw = False
        self.opp_gone = False
        self.listeners = []
        self.connections = 0
        self.bot_moves = []

    def fen(self):
        return START_FEN if self.initial_fen == "startpos" \
            else self.initial_fen

    def white_to_move(self):
        start_white = self.fen().split()[1] == "w"
        return start_white == (len(self.moves) % 2 == 0)

    def bot_to_move(self):
        return self.white_to_move() == (self.bot_color == "white")

    def state(self):
        opp = "bdraw" if self.bot_color == "white" else "wdraw"
        me = "wdraw" if self.bot_color == "white" else "bdraw"
        s = {"type": "gameState", "moves": " ".join(self.moves),
             "wtime": self.clock[0], "btime": self.clock[0],
             "winc": self.clock[1], "binc": self.clock[1],
             "status": self.status, opp: self.opp_draw, me: False}
        if self.winner:
            s["winner"] = self.winner
        return s

    def full(self, bot_id):
        bot = {"id": bot_id, "name": bot_id, "title": "BOT", "rating": 1500}
        opp = {"id": self.opponent_id, "name": self.opponent_id.title(),
               "rating": 1600,
               "title": self.opponent_title}
        white, black = (bot, opp) if self.bot_color == "white" else (opp, bot)
        st = self.state()
        st["type"] = "gameState"
        return {"type": "gameFull", "id": self.id,
                "variant": {"key": "standard" if self.initial_fen ==
                            "startpos" else "fromPosition"},
                "clock": {"initial": self.clock[0],
                          "increment": self.clock[1]},
                "speed": "blitz", "rated": self.rated,
                "initialFen": self.initial_fen, "white": white,
                "black": black, "state": st}


class FakeLichess:
    def __init__(self, token="lip_TESTTOKEN_abcdef123456", bot_id="zimuabot",
                 title="BOT"):
        self.token = token
        self.account = {"id": bot_id, "username": "ZimuaBot"}
        if title:
            self.account["title"] = title
        self.requests = []
        self.errors = []
        self.games = {}
        self.challenge_games = {}   # challenge id -> FakeGame started on accept
        self.rate_limit = {}        # path -> number of 429s still to return
        self.rate_limit_info = {}   # path -> {"key":.., "seconds":..} sent
                                    # as "ratelimit" in those 429 bodies
        self.start_delay = 0.05     # accept -> gameStart delay (s)
        self.online_bots = []       # /api/bot/online
        self.mm_outcomes = {}       # username.lower() -> scripted answer
        self.answer_delay = 0.1     # challenged bot answers after (s)
        self.out_challenges = {}    # our challenges: id -> {user, status}
        self.scopes = {"bot:play", "challenge:write"}
        self.mm_start_delay = 0.0
        self.mm_drop_create = set()
        self.online_stall = None
        self.bad_clock_limits = set()
        self.mm_counter = 0
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.closed = False
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                srv._handle(self, "GET")

            def do_POST(self):
                srv._handle(self, "POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    # -- test controls --
    def close(self):
        self.closed = True
        self.httpd.shutdown()
        self.httpd.server_close()

    def push_event(self, ev):
        self.events.put(ev)

    def add_game(self, game, start=True):
        with self.lock:
            self.games[game.id] = game
        if start:
            self.push_event({"type": "gameStart",
                             "game": {"gameId": game.id, "id": game.id}})
            if not game.bot_to_move():
                self._schedule_opponent(game)

    def challenge_event(self, cid, limit=180, inc=2, variant="standard",
                        rated=False, title=None, tc_type="clock",
                        challenger="someone"):
        tc = {"type": tc_type}
        if tc_type == "clock":
            tc.update(limit=limit, increment=inc)
        self.push_event({"type": "challenge", "challenge": {
            "id": cid, "variant": {"key": variant}, "rated": rated,
            "speed": "blitz", "timeControl": tc, "color": "random",
            "challenger": {"id": challenger, "name": challenger.title(),
                           "title": title, "rating": 1700},
            "destUser": {"id": self.account["id"]}}})

    @staticmethod
    def bot_user(name, rating=1500, speed="blitz", prov=False, **extra):
        perf = {"rating": rating, "games": 0 if prov else 100}
        if prov:
            perf["prov"] = True
        u = {"id": name.lower(), "username": name, "title": "BOT",
             "perfs": {speed: perf}}
        u.update(extra)
        return u

    def challenge_posts(self, user=None):
        """POSTs creating a challenge (not accept/decline/cancel)."""
        return [r for r in self.posts("/api/challenge/")
                if len(r["path"].strip("/").split("/")) == 3 and
                (user is None or r["path"].split("/")[3].lower() ==
                 user.lower())]

    def posts(self, prefix=""):
        return [r for r in self.requests
                if r["method"] == "POST" and r["path"].startswith(prefix)]

    def finish(self, game, status, winner=None):
        with self.lock:
            if game.status != "started":
                return
            game.status = status
            game.winner = winner
        self._broadcast(game, game.state())
        self._broadcast(game, None)
        self.push_event({"type": "gameFinish", "game": {"gameId": game.id,
                                                        "id": game.id}})

    # -- internals --
    def _broadcast(self, game, ev):
        with self.lock:
            ls = list(game.listeners)
            if ev is None:
                game.listeners = []
        for q in ls:
            q.put(ev)

    def _schedule_opponent(self, game):
        if game.opponent_delay is None:
            return
        t = threading.Timer(game.opponent_delay, self._opponent_move,
                            args=(game,))
        t.daemon = True
        t.start()

    def _opponent_move(self, game):
        with self.lock:
            if game.status != "started" or game.bot_to_move():
                return
            ply = len(game.moves)
            if game.gone_at is not None and ply >= game.gone_at:
                game.opp_gone = True
                gone = True
            else:
                gone = False
                legal = legal_moves(game.initial_fen, game.moves)
                game.moves.append(legal[0])
                game.opp_draw = (game.draw_offer_at is not None and
                                 len(game.moves) == game.draw_offer_at)
        if gone:
            self._broadcast(game, {"type": "opponentGone", "gone": True,
                                   "claimWinInSeconds": 1})
            time.sleep(1.0)
            self._broadcast(game, {"type": "opponentGone", "gone": True,
                                   "claimWinInSeconds": 0})
            return
        if len(game.moves) >= game.end_ply:   # game ends with this move
            self.finish(game, game.end_status, game.bot_color
                        if game.end_status != "draw" else None)
        else:
            self._broadcast(game, game.state())
            if game.opp_resign_at is not None and \
                    len(game.moves) == game.opp_resign_at:
                t = threading.Timer(0.2, self.finish, args=(
                    game, "resign", game.bot_color))
                t.daemon = True
                t.start()

    def _send(self, h, code, obj=None):
        body = json.dumps(obj if obj is not None else {"ok": True}).encode()
        h.send_response(code)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def _stream(self, h, first, q):
        h.send_response(200)
        h.send_header("Content-Type", "application/x-ndjson")
        h.end_headers()
        try:
            for ev in first:
                h.wfile.write((json.dumps(ev) + "\n").encode())
            h.wfile.flush()
            while not self.closed:
                try:
                    ev = q.get(timeout=0.3)
                except queue.Empty:
                    h.wfile.write(b"\n")   # keep-alive
                    h.wfile.flush()
                    continue
                if ev is None:
                    return
                h.wfile.write((json.dumps(ev) + "\n").encode())
                h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _stalled_stream(self, h, items):
        h.send_response(200)
        h.send_header("Content-Type", "application/x-ndjson")
        h.end_headers()
        end = time.time() + self.online_stall
        try:
            while time.time() < end and not self.closed:
                h.wfile.write(b"\n")   # keep-alive only
                h.wfile.flush()
                time.sleep(0.1)
            for ev in items:
                h.wfile.write((json.dumps(ev) + "\n").encode())
            h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        h.close_connection = True

    def _handle(self, h, method):
        parsed = urllib.parse.urlsplit(h.path)
        path, query = parsed.path, urllib.parse.parse_qs(parsed.query)
        form = {}
        if method == "POST":
            n = int(h.headers.get("Content-Length") or 0)
            raw = h.rfile.read(n).decode() if n else ""
            form = {k: v[0] for k, v in urllib.parse.parse_qs(raw).items()}
        rec = {"method": method, "path": path, "form": form,
               "query": {k: v[0] for k, v in query.items()},
               "time": time.time()}
        with self.lock:
            self.requests.append(rec)
            left = self.rate_limit.get(path, 0)
            if left:
                self.rate_limit[path] = left - 1
        if h.headers.get("Authorization") != "Bearer " + self.token:
            self.errors.append("bad auth on %s" % path)
            return self._send(h, 401, {"error": "No such token"})
        if left:
            body = {"error": "Too many requests"}
            if path in self.rate_limit_info:
                body["ratelimit"] = self.rate_limit_info[path]
            return self._send(h, 429, body)
        parts = path.strip("/").split("/")
        try:
            return self._route(h, method, parts, form, rec)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _route(self, h, method, parts, form, rec):
        bot_id = self.account["id"]
        if method == "GET" and parts == ["api", "account"]:
            return self._send(h, 200, self.account)
        if method == "GET" and parts == ["api", "bot", "online"]:
            nb = int(rec["query"].get("nb", 50))
            q = queue.Queue()
            q.put(None)
            if self.online_stall:
                return self._stalled_stream(h, list(self.online_bots)[:nb])
            return self._stream(h, list(self.online_bots)[:nb], q)
        if method == "GET" and parts == ["api", "stream", "event"]:
            return self._stream(h, [], self.events)
        if method == "GET" and parts[:4] == ["api", "bot", "game", "stream"]:
            game = self.games.get(parts[4])
            if not game:
                return self._send(h, 404, {"error": "No such game"})
            q = queue.Queue()
            with self.lock:
                game.connections += 1
                full = game.full(bot_id)
                done = game.status != "started"
                if not done:
                    game.listeners.append(q)
            if done:
                q.put(None)
            return self._stream(h, [full], q)
        if method != "POST":
            return self._send(h, 404, {"error": "not found"})
        if parts == ["api", "bot", "account", "upgrade"]:
            self.account["title"] = "BOT"
            return self._send(h, 200)
        if parts[:2] == ["api", "challenge"] and len(parts) == 4:
            cid, action = parts[2], parts[3]
            if action == "accept" and cid in self.challenge_games:
                g = self.challenge_games.pop(cid)
                threading.Timer(self.start_delay, self.add_game,
                                args=(g,)).start()
            if action == "cancel":
                with self.lock:
                    oc = self.out_challenges.get(cid)
                    ok = oc is not None and oc["status"] == "created"
                    if ok:
                        oc["status"] = "canceled"
                if not ok:
                    return self._send(h, 404, {"error": "No such challenge"})
                self._send(h, 200)
                self.push_event({"type": "challengeCanceled", "challenge": {
                    "id": cid, "status": "canceled",
                    "destUser": {"id": oc["user"]}}})
                return
            return self._send(h, 200)
        if parts[:2] == ["api", "challenge"] and len(parts) == 3:
            return self._create_challenge(h, parts[2], form)
        if parts[:3] == ["api", "bot", "game"] and len(parts) >= 5:
            return self._game_post(h, self.games.get(parts[3]), parts[4:],
                                   form, rec)
        return self._send(h, 404, {"error": "not found"})

    def _create_challenge(self, h, user, form):
        if "challenge:write" not in self.scopes:
            return self._send(h, 403, {"error": "Missing scope"})
        if int(form.get("clock.limit", 0)) in self.bad_clock_limits:
            return self._send(h, 400, {"clock.limit": ["Invalid value"]})
        outcome = self.mm_outcomes.get(user.lower())
        if outcome and outcome[0] == "vsbot_limit":
            # that bot played its 100 bot games today (bot.vsBot.day)
            return self._send(h, 400, {
                "error": "%s played 100 games against other bots today, "
                         "please wait until later to challenge them." % user,
                "ratelimit": {"key": "bot.vsBot.day",
                              "seconds": outcome[1]}})
        if outcome is None:
            return self._send(h, 200, {"challenge": {
                "id": "out" + user[:4], "status": "created"}})
        with self.lock:
            self.mm_counter += 1
            cid = "mm%06d" % self.mm_counter
            self.out_challenges[cid] = {"user": user.lower(),
                                        "status": "created", "form": form}
        bot_id = self.account["id"]
        # newer Lichess answers with the challenge itself (older: wrapped)
        if user.lower() in self.mm_drop_create:
            h.close_connection = True   # created, but no response
        else:
            self._send(h, 200, {"id": cid, "status": "created",
                                "challenger": {"id": bot_id},
                                "destUser": {"id": user.lower()}})
        # Lichess echoes our own challenge on our event stream
        self.push_event({"type": "challenge", "challenge": {
            "id": cid, "variant": {"key": "standard"},
            "rated": form.get("rated") == "true", "speed": "blitz",
            "timeControl": {"type": "clock",
                            "limit": int(form.get("clock.limit", 0)),
                            "increment": int(form.get("clock.increment",
                                                      0))},
            "color": "random",
            "challenger": {"id": bot_id, "name": self.account["username"],
                           "title": "BOT", "rating": 1500},
            "destUser": {"id": user.lower()}}})
        if outcome == "ignore":
            return
        kind, arg = outcome

        def answer():
            with self.lock:
                oc = self.out_challenges[cid]
                if oc["status"] != "created":
                    return
                oc["status"] = "accepted" if kind == "accept" \
                    else "declined"
            if kind == "accept":
                kw = dict(arg or {})
                kw.setdefault("opponent_id", user.lower())
                g = FakeGame(cid, **kw)
                if self.mm_start_delay:
                    with self.lock:
                        self.games[cid] = g   # accepted: the game exists
                    t2 = threading.Timer(self.mm_start_delay, self.add_game,
                                         args=(g,))
                    t2.daemon = True
                    t2.start()
                else:
                    self.add_game(g)
            else:
                self.push_event({"type": "challengeDeclined", "challenge": {
                    "id": cid, "status": "declined",
                    "destUser": {"id": user.lower()},
                    "declineReason": "I'm not accepting challenges at the "
                    "moment." if arg is None else arg,
                    "declineReasonKey": arg or "generic"}})
        t = threading.Timer(self.answer_delay, answer)
        t.daemon = True
        t.start()

    def _game_post(self, h, game, rest, form, rec):
        if game is None:
            return self._send(h, 404, {"error": "No such game"})
        action = rest[0]
        bot_color = game.bot_color
        opp_color = "black" if bot_color == "white" else "white"
        if action == "chat":
            return self._send(h, 200)
        if action == "move":
            uci = rest[1]
            with self.lock:
                limited = game.move_429 > 0
                if limited:
                    game.move_429 -= 1
            if limited:
                return self._send(h, 429, {"error": "Too many requests"})
            with self.lock:
                if game.status != "started":
                    err = "game over"
                elif not game.bot_to_move():
                    err = "Not your turn"
                elif uci not in legal_moves(game.initial_fen, game.moves):
                    err = "illegal move %s" % uci
                else:
                    err = None
                    game.moves.append(uci)
                    game.bot_moves.append(uci)
                    game.opp_draw = False
                ply = len(game.moves)
            if err:
                self.errors.append("%s: %s" % (game.id, err))
                return self._send(h, 400, {"error": err})
            if ply in game.drop_response_at:
                h.close_connection = True   # applied, but no response
            else:
                self._send(h, 200)
            if ply in game.disconnect_at:
                self._broadcast(game, None)   # drop all game streams
            else:
                self._broadcast(game, game.state())
            if ply >= game.end_ply:
                self.finish(game, game.end_status,
                            bot_color if game.end_status != "draw" else None)
            else:
                self._schedule_opponent(game)
            return
        if action == "abort":
            self._send(h, 200)
            return self.finish(game, "aborted")
        if action == "resign":
            self._send(h, 200)
            return self.finish(game, "resign", opp_color)
        if action == "draw":
            self._send(h, 200)
            if rest[1] == "yes" and game.opp_draw:
                self.finish(game, "draw")
            elif rest[1] == "no":
                game.opp_draw = False
            return
        if action == "claim-victory":
            if not game.opp_gone:
                self.errors.append("%s: claim while opponent present"
                                   % game.id)
                return self._send(h, 400, {"error": "opponent is present"})
            self._send(h, 200)
            return self.finish(game, "timeout", bot_color)
        return self._send(h, 404, {"error": "not found"})
