"""A scripted fake of the Lichess Bot API for tests (stdlib only).

FakeLichess runs a threaded http.server on 127.0.0.1 (random port).  It
serves the account, the event stream and per-game streams, referees the
bot's moves (turn + legality via tests_support.chessutil), plays the
opponent (first legal move) and records every request in `requests`.
Protocol violations (move out of turn, illegal move, bad auth) go to
`errors`.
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
                 drop_response_at=(), move_429=0, opp_resign_at=None):
        self.id = gid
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
        opp = {"id": "opponent", "name": "Opponent", "rating": 1600,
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
        self.start_delay = 0.05     # accept -> gameStart delay (s)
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
            return self._send(h, 429, {"error": "Too many requests"})
        parts = path.strip("/").split("/")
        try:
            return self._route(h, method, parts, form, rec)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _route(self, h, method, parts, form, rec):
        bot_id = self.account["id"]
        if method == "GET" and parts == ["api", "account"]:
            return self._send(h, 200, self.account)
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
            return self._send(h, 200)
        if parts[:2] == ["api", "challenge"] and len(parts) == 3:
            return self._send(h, 200, {"challenge": {
                "id": "out" + parts[2][:4], "status": "created"}})
        if parts[:3] == ["api", "bot", "game"] and len(parts) >= 5:
            return self._game_post(h, self.games.get(parts[3]), parts[4:],
                                   form, rec)
        return self._send(h, 404, {"error": "not found"})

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
