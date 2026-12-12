#!/usr/bin/env python3
"""Round-robin UCI tournament runner with a live web interface.

Plays every engine against every other with color-swapped pairs, real
clock time controls, and full result tracking. Any UCI engine can play —
add third-party engines to engines.json.

Usage:
    .venv/bin/python tournament.py --name night1 \
        --engines engines.json --iterations 10 \
        --base-time 10 --increment 0.1 [--move-cap 5] [--port 8080]

Then open http://127.0.0.1:8080 to watch live games, standings, the
crosstable, and replay any finished game. State is persisted under
tournaments/<name>/ after every game; restarting with the same --name
resumes where it left off.

Games run strictly one at a time: this machine has asymmetric CPU cores
and concurrent games bias results (see matches/README.md).
"""

import argparse
import json
import math
import os
import queue
import random
import re
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

try:
    import chess
    import chess.pgn
except ImportError:
    sys.exit("tournament.py needs python-chess (referee):\n"
             "  .venv/bin/pip install -r requirements.txt\n"
             "then run with .venv/bin/python tournament.py ...")

from match import OPENINGS, WARMUP_FENS

MATE_SCORE = 30000
WIN_ADJ_SCORE, WIN_ADJ_PLIES = 700, 4
DRAW_ADJ_SCORE, DRAW_ADJ_PLIES, DRAW_ADJ_MIN_PLY = 15, 8, 100
FLAG_GRACE = 0.15  # seconds of forgiveness on flag fall (I/O overhead)

STATE_LOCK = threading.Lock()
STATE = {
    "name": "",
    "tc": "",
    "engines": [],          # [{name, games, wins, losses, draws, score, elo}]
    "pairwise": {},         # "i-j" -> {w, l, d}  (from i's perspective)
    "games": [],            # per-game records
    "live": None,           # {id, white, black, moves, fens, wtime, btime}
    "total_games": 0,
    "upcoming": [],         # next pairings: [{id, white, black, opening}]
    "done": False,
    "started": time.time(),
    "live_ver": 0,
}


# ---------------------------------------------------------------------------
# Engine process (queue-based reader so reads can time out)
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, name, cmd, options=None):
        self.name = name
        self.cmd = cmd if isinstance(cmd, list) else shlex.split(cmd)
        # UCI options sent after the handshake, e.g. {"UCI_Elo": 2000}
        self.options = dict(options or {})
        self.proc = None
        self.lines = None
        self.last_score = None  # cp, side-to-move perspective
        self.last_info = {}     # latest UCI info: depth, score, nodes, pv, ...
        self.games_since_start = 0

    def start(self):
        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            cwd=os.path.dirname(os.path.abspath(__file__)))
        self.lines = queue.Queue()

        def reader(pipe, q):
            for line in pipe:
                q.put(line.strip())
            q.put(None)

        threading.Thread(target=reader, args=(self.proc.stdout, self.lines),
                         daemon=True).start()
        self.send("uci")
        advertised = {}
        deadline = time.time() + 20
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.time()))
            except queue.Empty:
                raise RuntimeError("%s: timeout waiting for uciok" % self.name)
            if line is None:
                raise RuntimeError("%s: engine died" % self.name)
            if line.startswith("uciok"):
                break
            if line.startswith("option name "):
                rest = line[len("option name "):]
                opt = rest.split(" type ")[0].strip()
                advertised[opt.lower()] = opt
        for key, value in self.options.items():
            # UCI option names are case-insensitive; refuse unknown ones so
            # a typo cannot silently leave an engine at full strength.
            real = advertised.get(str(key).lower())
            if real is None:
                raise RuntimeError("%s: engine has no UCI option %r"
                                   % (self.name, key))
            if isinstance(value, bool):
                value = "true" if value else "false"
            self.send("setoption name %s value %s" % (real, value))
        self.send("isready")
        self.wait_for("readyok", 20)

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_for(self, token, timeout):
        deadline = time.time() + timeout
        while True:
            remain = deadline - time.time()
            if remain <= 0:
                raise RuntimeError("%s: timeout waiting for %s"
                                   % (self.name, token))
            try:
                line = self.lines.get(timeout=remain)
            except queue.Empty:
                raise RuntimeError("%s: timeout waiting for %s"
                                   % (self.name, token))
            if line is None:
                raise RuntimeError("%s: engine died" % self.name)
            if line.startswith(token):
                return line
            self._note_score(line)

    def _note_score(self, line):
        if not line.startswith("info"):
            return
        t = line.split()
        info = {}
        try:
            for key in ("depth", "seldepth", "nodes", "nps", "time"):
                if key in t:
                    info[key] = int(t[t.index(key) + 1])
            if "score" in t:
                i = t.index("score")
                if t[i + 1] == "cp":
                    info["score_cp"] = int(t[i + 2])
                    self.last_score = info["score_cp"]
                elif t[i + 1] == "mate":
                    n = int(t[i + 2])
                    info["score_mate"] = n
                    self.last_score = MATE_SCORE - abs(n) if n > 0 \
                        else -MATE_SCORE + abs(n)
            if "pv" in t:
                info["pv"] = t[t.index("pv") + 1:]
        except (ValueError, IndexError):
            pass
        if info:
            self.last_info.update(info)

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok", 20)
        self.last_score = None
        self.last_info = {}

    def bestmove(self, moves, wtime, btime, inc, cap, on_info=None):
        """Ask for a move under the given clock (all seconds).
        Returns (uci_move, elapsed_seconds). on_info(), if given, is called
        after every UCI info line so callers can stream the live search."""
        pos = "position startpos"
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        self.last_info = {}
        self.send("go wtime %d btime %d winc %d binc %d" % (
            max(1, int(wtime * 1000)), max(1, int(btime * 1000)),
            int(inc * 1000), int(inc * 1000)))
        start = time.time()
        stop_sent = False
        hard_deadline = start + min(wtime, cap) + 30 if cap \
            else start + wtime + 30
        while True:
            timeout = 0.1 if (cap and not stop_sent) else 5.0
            try:
                line = self.lines.get(timeout=timeout)
            except queue.Empty:
                line = ""
            if line is None:
                raise RuntimeError("%s: engine died mid-search" % self.name)
            if line:
                self._note_score(line)
                if on_info is not None and line.startswith("info"):
                    on_info()
                if line.startswith("bestmove"):
                    return line.split()[1], time.time() - start
            now = time.time()
            if cap and not stop_sent and now - start >= cap:
                self.send("stop")
                stop_sent = True
            if now > hard_deadline:
                raise RuntimeError("%s: unresponsive after deadline"
                                   % self.name)

    def quit(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def warm_up(self, nodes):
        """Identical node-limited searches on WARMUP_FENS (see match.py):
        every process compiles from the same positions, so long-lived
        engine processes do not drift to different speeds."""
        self.games_since_start = 0
        if not nodes:
            return
        for fen in WARMUP_FENS:
            self.send("position fen " + fen)
            self.send("go nodes %d" % nodes)
            self.wait_for("bestmove", nodes / 1000.0 + 30)
        self.new_game()

    def restart(self, warmup_nodes=0):
        self.quit()
        self.start()
        self.warm_up(warmup_nodes)


# ---------------------------------------------------------------------------
# Game play
# ---------------------------------------------------------------------------


def _opening_names():
    """Opening names, read from the comments beside match.py's book lines."""
    names = {}
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "match.py")) as f:
            for line in f:
                m = re.match(r'\s*"([a-h1-8qrbn ]+)",\s*#\s*(.+?)\s*$', line)
                if m:
                    names[m.group(1)] = m.group(2)
    except OSError:
        pass
    return names


OPENING_NAMES = _opening_names()


def pv_to_san(board, pv, limit=16):
    """Convert a UCI PV to SAN from `board` (not modified). Stops at the
    first move that is illegal (stale PVs happen mid-search)."""
    out = []
    b = board.copy(stack=False)
    for uci in (pv or [])[:limit]:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in b.legal_moves:
            break
        out.append(b.san(mv))
        b.push(mv)
    return out


def _info_view(info, board):
    """A JSON-friendly copy of a UCI info dict with the PV in SAN."""
    v = {k: info[k] for k in ("depth", "seldepth", "nodes", "nps", "time",
                              "score_cp", "score_mate") if k in info}
    pv = info.get("pv") or []
    v["pv"] = pv[:16]
    v["pv_san"] = pv_to_san(board, pv)
    return v


def play_game(game_id, white, black, opening, cfg):
    """Returns a game record dict. Updates STATE['live'] as it goes."""
    board = chess.Board()
    moves, sans = [], []
    fens = [board.fen()]
    for mv in opening:
        move = chess.Move.from_uci(mv)
        sans.append(board.san(move))
        board.push(move)
        moves.append(mv)
        fens.append(board.fen())
    book_plies = len(moves)
    opening_name = OPENING_NAMES.get(" ".join(opening), "")
    white.new_game()
    black.new_game()
    clocks = {chess.WHITE: cfg["base_time"], chess.BLACK: cfg["base_time"]}
    win_streak = draw_streak = 0
    result, reason = None, None
    t0 = time.time()
    n = len(moves)
    scores = [None] * n   # white-perspective cp, one per ply
    times = [None] * n    # seconds spent on each ply
    depths = [None] * n   # search depth reached on each ply
    nodes = [None] * n    # nodes searched on each ply
    pvs = [None] * n      # first moves of each ply's PV (uci)
    last_info = {chess.WHITE: {}, chess.BLACK: {}}  # last completed search
    think = {"side": board.turn, "start": time.time(), "info": {},
             "pushed": 0.0}

    def update_live():
        thinking = None
        if result is None:
            thinking = {"side": "w" if think["side"] == chess.WHITE else "b",
                        "start": think["start"],
                        "info": _info_view(think["info"], board)}
        with STATE_LOCK:
            STATE["live"] = {
                "id": game_id, "white": white.name, "black": black.name,
                "opening": opening_name, "book_plies": book_plies,
                "moves": list(moves), "san": list(sans), "fens": list(fens),
                "wtime": clocks[chess.WHITE], "btime": clocks[chess.BLACK],
                "scores": list(scores), "times": list(times),
                "depths": list(depths),
                "winfo": dict(last_info[chess.WHITE]),
                "binfo": dict(last_info[chess.BLACK]),
                "thinking": thinking, "started": t0,
            }
            STATE["live_ver"] = STATE.get("live_ver", 0) + 1

    def on_info():
        now = time.time()
        if now - think["pushed"] >= 0.25:
            think["pushed"] = now
            think["info"] = dict(mover.last_info)
            update_live()

    update_live()
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            reason = outcome.termination.name.lower().replace("_", " ")
            break
        if cfg["adjudicate"] and len(moves) >= cfg["max_plies"]:
            result, reason = "1/2-1/2", "adjudicated: max game length"
            break

        mover = white if board.turn == chess.WHITE else black
        side = board.turn
        think.update(side=side, start=time.time(), info={}, pushed=0.0)
        update_live()
        try:
            mv, elapsed = mover.bestmove(
                moves, clocks[chess.WHITE], clocks[chess.BLACK],
                cfg["increment"], cfg["move_cap"], on_info=on_info)
        except RuntimeError as exc:
            mover.restart()
            result = "0-1" if side == chess.WHITE else "1-0"
            reason = "forfeit: engine error (%s)" % exc
            break

        clocks[side] -= elapsed
        if clocks[side] < -FLAG_GRACE:
            result = "0-1" if side == chess.WHITE else "1-0"
            reason = "forfeit: flag fell"
            break
        clocks[side] = max(clocks[side], 0.0) + cfg["increment"]

        move = chess.Move.from_uci(mv) if mv != "0000" else None
        if move is None or move not in board.legal_moves:
            result = "0-1" if side == chess.WHITE else "1-0"
            reason = "forfeit: illegal move %s" % mv
            break
        info = dict(mover.last_info)
        last_info[side] = _info_view(info, board)
        sans.append(board.san(move))
        board.push(move)
        moves.append(mv)
        fens.append(board.fen())
        times.append(round(elapsed, 3))
        depths.append(info.get("depth"))
        nodes.append(info.get("nodes"))
        pvs.append((info.get("pv") or [])[:8] or None)
        if mover.last_score is None:
            scores.append(None)
        else:
            scores.append(mover.last_score if side == chess.WHITE
                          else -mover.last_score)
        think.update(side=board.turn, start=time.time(), info={}, pushed=0.0)
        update_live()

        # Score adjudication (both engines' views, white perspective).
        # With --no-adjudication, games run to a natural finish only.
        if not cfg["adjudicate"]:
            continue
        ws = white.last_score
        bs = -black.last_score if black.last_score is not None else None
        if ws is not None and bs is not None:
            if ws >= WIN_ADJ_SCORE and bs >= WIN_ADJ_SCORE:
                win_streak = win_streak + 1 if win_streak >= 0 else 1
            elif ws <= -WIN_ADJ_SCORE and bs <= -WIN_ADJ_SCORE:
                win_streak = win_streak - 1 if win_streak <= 0 else -1
            else:
                win_streak = 0
            if win_streak >= WIN_ADJ_PLIES:
                result, reason = "1-0", "adjudicated: both agree white wins"
                break
            if win_streak <= -WIN_ADJ_PLIES:
                result, reason = "0-1", "adjudicated: both agree black wins"
                break
            if (len(moves) >= DRAW_ADJ_MIN_PLY and abs(ws) <= DRAW_ADJ_SCORE
                    and abs(bs) <= DRAW_ADJ_SCORE):
                draw_streak += 1
                if draw_streak >= DRAW_ADJ_PLIES:
                    result, reason = "1/2-1/2", "adjudicated: dead draw"
                    break
            else:
                draw_streak = 0

    return {
        "id": game_id, "white": white.name, "black": black.name,
        "result": result, "reason": reason, "plies": len(moves),
        "moves": moves, "opening": " ".join(opening), "scores": scores,
        "opening_name": opening_name, "book_plies": book_plies,
        "times": times, "depths": depths, "nodes": nodes, "pvs": pvs,
        "duration": round(time.time() - t0, 1), "ended": time.time(),
    }


def write_pgn(rec, cfg, out_dir):
    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    book = rec.get("book_plies", 0)
    scores = rec.get("scores") or []
    depths = rec.get("depths") or []
    times = rec.get("times") or []
    for i, mv in enumerate(rec["moves"]):
        move = chess.Move.from_uci(mv)
        board.push(move)
        node = node.add_variation(move)
        if i < book:
            if i == book - 1:
                node.comment = "book"
            continue
        # cutechess-style move comment: {+0.32/14 1.25s}
        parts = []
        s = scores[i] if i < len(scores) else None
        if s is not None:
            mover = s if i % 2 == 0 else -s  # back to mover's perspective
            if abs(mover) >= MATE_SCORE - 1000:
                ev = "%sM%d" % ("+" if mover > 0 else "-",
                                MATE_SCORE - abs(mover))
            else:
                ev = "%+.2f" % (mover / 100.0)
            d = depths[i] if i < len(depths) else None
            parts.append(ev + ("/%d" % d if d else ""))
        t = times[i] if i < len(times) else None
        if t is not None:
            parts.append("%.2fs" % t)
        if parts:
            node.comment = " ".join(parts)
    game.headers["Event"] = cfg["name"]
    game.headers["Site"] = "tournament.py"
    game.headers["Round"] = str(rec["id"] + 1)
    game.headers["White"] = rec["white"]
    game.headers["Black"] = rec["black"]
    game.headers["Result"] = rec["result"]
    game.headers["TimeControl"] = "%g+%g" % (cfg["base_time"],
                                             cfg["increment"])
    if rec.get("opening_name"):
        game.headers["Opening"] = rec["opening_name"]
    game.headers["PlyCount"] = str(rec["plies"])
    game.headers["Termination"] = rec["reason"]
    text = str(game) + "\n\n"
    with open(os.path.join(out_dir, "games",
                           "game-%04d.pgn" % (rec["id"] + 1)), "w") as f:
        f.write(text)
    with open(os.path.join(out_dir, "all.pgn"), "a") as f:
        f.write(text)


# ---------------------------------------------------------------------------
# Standings
# ---------------------------------------------------------------------------

def fit_elo(names, games):
    """Simple Bradley-Terry / Elo fit over all results, anchored at mean 0."""
    elo = {n: 0.0 for n in names}
    recs = [(g["white"], g["black"], {"1-0": 1.0, "0-1": 0.0}.get(
        g["result"], 0.5)) for g in games if g["result"]]
    for _ in range(300):
        grad = {n: 0.0 for n in names}
        cnt = {n: 0 for n in names}
        for w, b, s in recs:
            ew = 1.0 / (1.0 + 10 ** ((elo[b] - elo[w]) / 400.0))
            grad[w] += s - ew
            grad[b] += (1.0 - s) - (1.0 - ew)
            cnt[w] += 1
            cnt[b] += 1
        for n in names:
            if cnt[n]:
                elo[n] += 25.0 * grad[n] / cnt[n]
        mean = sum(elo.values()) / len(elo)
        for n in names:
            elo[n] -= mean
    return {n: round(v) for n, v in elo.items()}


def elo_error(st):
    """Approximate 95% error bar (Elo) of an engine's rating vs the field,
    from its own W/D/L trinomial variance."""
    n = st["games"]
    if n < 2:
        return None
    p = st["score"] / n
    var = (st["wins"] * (1 - p) ** 2 + st["losses"] * p ** 2
           + st["draws"] * (0.5 - p) ** 2) / n
    se = math.sqrt(var / n)

    def elo(x):
        x = min(max(x, 1e-3), 1 - 1e-3)
        return -400.0 * math.log10(1.0 / x - 1.0)

    return round((elo(p + 1.96 * se) - elo(p - 1.96 * se)) / 2)


def rebuild_standings(cfg, games):
    names = [e["name"] for e in cfg["engines"]]
    stats = {n: {"name": n, "games": 0, "wins": 0, "losses": 0,
                 "draws": 0, "score": 0.0} for n in names}
    pairwise = {}
    for g in games:
        if not g["result"]:
            continue
        w, b, r = g["white"], g["black"], g["result"]
        for n, s in ((w, {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)),
                     (b, {"1-0": 0.0, "0-1": 1.0}.get(r, 0.5))):
            st = stats[n]
            st["games"] += 1
            st["score"] += s
            if s == 1.0:
                st["wins"] += 1
            elif s == 0.0:
                st["losses"] += 1
            else:
                st["draws"] += 1
        key = "%s|%s" % (w, b)
        pw = pairwise.setdefault(key, {"w": 0, "l": 0, "d": 0})
        if r == "1-0":
            pw["w"] += 1
        elif r == "0-1":
            pw["l"] += 1
        else:
            pw["d"] += 1
    elos = fit_elo(names, games)
    table = []
    for n in names:
        st = stats[n]
        st["pct"] = round(100.0 * st["score"] / st["games"], 1) \
            if st["games"] else 0.0
        st["elo"] = elos[n]
        st["elo_err"] = elo_error(st)
        table.append(st)
    table.sort(key=lambda s: (-s["elo"], -s["score"]))
    return table, pairwise


# ---------------------------------------------------------------------------
# Tournament worker
# ---------------------------------------------------------------------------

def build_schedule(cfg):
    """List of (white_idx, black_idx, opening) — deterministic, resumable.

    Openings are assigned per pairing from a book shuffled by book_seed.
    If order_seed is set, the play order of the games is shuffled by it
    (deterministically, so resume still maps game id -> pairing stably)
    instead of the fixed round-robin order.
    """
    n = len(cfg["engines"])
    book = list(OPENINGS)
    random.Random(cfg["book_seed"]).shuffle(book)
    schedule = []
    k = 0
    for _ in range(cfg["iterations"]):
        for i in range(n):
            for j in range(i + 1, n):
                opening = book[k % len(book)].split()
                k += 1
                schedule.append((i, j, opening))
                schedule.append((j, i, opening))
    if cfg.get("order_seed"):
        random.Random(cfg["order_seed"]).shuffle(schedule)
    return schedule


def save_state(out_dir, cfg, games):
    table, pairwise = rebuild_standings(cfg, games)
    with STATE_LOCK:
        STATE["engines"] = table
        STATE["pairwise"] = pairwise
        STATE["games"] = [{k: g.get(k) for k in
                           ("id", "white", "black", "result", "reason",
                            "plies", "duration", "opening_name", "ended")}
                          for g in games]
    tmp = os.path.join(out_dir, "state.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"config": cfg, "games": games}, f)
    os.replace(tmp, os.path.join(out_dir, "state.json"))


def worker(cfg, out_dir, games):
    schedule = build_schedule(cfg)
    with STATE_LOCK:
        STATE["total_games"] = len(schedule)
    engines = {}
    try:
        for e in cfg["engines"]:
            eng = Engine(e["name"], e["cmd"], e.get("options"))
            try:
                eng.start()
            except (OSError, RuntimeError) as exc:
                # A start-up failure (bad command, unknown UCI option, ...)
                # would otherwise leave the web server running with no
                # games: report it and stop the whole process.
                msg = str(exc)
                if not msg.startswith(e["name"]):
                    msg = "%s: %s" % (e["name"], msg)
                print("error: cannot start engine %s" % msg, flush=True)
                eng.quit()
                for other in engines.values():
                    other.quit()
                os._exit(1)
            eng.warm_up(cfg.get("warmup_nodes", 0))
            engines[e["name"]] = eng
        done_ids = {g["id"] for g in games}
        for gid, (wi, bi, opening) in enumerate(schedule):
            if gid in done_ids:
                continue
            white = engines[cfg["engines"][wi]["name"]]
            black = engines[cfg["engines"][bi]["name"]]
            # Long-lived processes settle at different JIT-dependent speeds;
            # restart each engine every N of its games (with the identical
            # warm-up) so no engine keeps a lucky or unlucky process.
            every = cfg.get("restart_every", 0)
            for eng in (white, black):
                if every and eng.games_since_start >= every:
                    eng.restart(cfg.get("warmup_nodes", 0))
                eng.games_since_start += 1
            upcoming = []
            for uid in range(gid + 1, len(schedule)):
                if uid in done_ids:
                    continue
                uw, ub, uop = schedule[uid]
                upcoming.append({
                    "id": uid, "white": cfg["engines"][uw]["name"],
                    "black": cfg["engines"][ub]["name"],
                    "opening": OPENING_NAMES.get(" ".join(uop), "")})
                if len(upcoming) >= 8:
                    break
            with STATE_LOCK:
                STATE["upcoming"] = upcoming
            rec = play_game(gid, white, black, opening, cfg)
            games.append(rec)
            games.sort(key=lambda g: g["id"])
            write_pgn(rec, cfg, out_dir)
            save_state(out_dir, cfg, games)
            print("game %d/%d  %s vs %s: %s (%s)" % (
                gid + 1, len(schedule), rec["white"], rec["black"],
                rec["result"], rec["reason"]), flush=True)
    finally:
        for eng in engines.values():
            eng.quit()
    with STATE_LOCK:
        STATE["live"] = None
        STATE["upcoming"] = []
        STATE["done"] = True
    print("tournament complete.", flush=True)


# ---------------------------------------------------------------------------
# Web interface (the page itself lives in web/tournament.html)
# ---------------------------------------------------------------------------

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def piece_svg(code):
    """Standalone SVG for one piece ('wN', 'bQ', ...), using python-chess's
    built-in piece set."""
    import chess.svg
    sym = code[1].upper() if code[0] == "w" else code[1].lower()
    return ('<svg xmlns="http://www.w3.org/2000/svg" '
            'xmlns:xlink="http://www.w3.org/1999/xlink" '
            'viewBox="0 0 45 45">%s</svg>' % chess.svg.PIECES[sym])


def game_view(rec):
    """Everything the replay viewer needs for one finished game."""
    board = chess.Board()
    fens, sans, pv_san = [board.fen()], [], []
    pvs = rec.get("pvs") or []
    for i, mv in enumerate(rec["moves"]):
        move = chess.Move.from_uci(mv)
        pv_san.append(pv_to_san(board, pvs[i]) if i < len(pvs) and pvs[i]
                      else None)
        sans.append(board.san(move))
        board.push(move)
        fens.append(board.fen())
    return {
        "id": rec["id"], "white": rec["white"], "black": rec["black"],
        "result": rec["result"], "reason": rec["reason"],
        "moves": rec["moves"], "san": sans, "fens": fens,
        "scores": rec.get("scores"), "times": rec.get("times"),
        "depths": rec.get("depths"), "nodes": rec.get("nodes"),
        "pvs": rec.get("pvs"), "pv_san": pv_san,
        "opening": rec.get("opening_name") or OPENING_NAMES.get(
            rec.get("opening", ""), ""),
        "book_plies": rec.get("book_plies",
                              len(rec.get("opening", "").split())),
        "duration": rec.get("duration"), "ended": rec.get("ended"),
    }


def make_handler(cfg, out_dir, games):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, cache=False):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=86400"
                             if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(json.dumps(obj, separators=(",", ":")),
                       "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/" or path.startswith("/game/"):
                with open(os.path.join(WEB_DIR, "tournament.html"),
                          "rb") as f:
                    return self._send(f.read(), "text/html; charset=utf-8")
            if path == "/api/state":
                with STATE_LOCK:
                    snap = {k: v for k, v in STATE.items() if k != "live"}
                    snap["live_id"] = STATE["live"]["id"] \
                        if STATE["live"] else None
                snap["now"] = time.time()
                return self._json(snap)
            if path == "/api/live":
                with STATE_LOCK:
                    snap = {"live": STATE["live"], "ver": STATE["live_ver"],
                            "done_games": len(STATE["games"]),
                            "done": STATE["done"]}
                snap["now"] = time.time()
                return self._json(snap)
            m = re.match(r"^/piece/([wb][PNBRQK])\.svg$", path)
            if m:
                return self._send(piece_svg(m.group(1)), "image/svg+xml",
                                  cache=True)
            m = re.match(r"^/api/game/(\d+)$", path)
            if m:
                gid = int(m.group(1))
                rec = next((g for g in list(games) if g["id"] == gid), None)
                if rec is None:
                    self.send_error(404)
                    return
                return self._json(game_view(rec))
            if path == "/pgn/all":
                fp = os.path.join(out_dir, "all.pgn")
                if os.path.exists(fp):
                    with open(fp) as f:
                        return self._send(f.read(), "application/x-chess-pgn")
                self.send_error(404)
                return
            m = re.match(r"^/pgn/(\d+)$", path)
            if m:
                fp = os.path.join(out_dir, "games",
                                  "game-%04d.pgn" % (int(m.group(1)) + 1))
                if os.path.exists(fp):
                    with open(fp) as f:
                        return self._send(f.read(), "application/x-chess-pgn")
                self.send_error(404)
                return
            self.send_error(404)

    return Handler


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True,
                    help="tournament name (results in tournaments/<name>/)")
    ap.add_argument("--engines", default="engines.json",
                    help="JSON file listing engines: [{name, cmd}, ...]")
    ap.add_argument("--iterations", type=int, default=10,
                    help="color-swapped pairs per pairing "
                         "(10 = 20 games against each opponent)")
    ap.add_argument("--base-time", type=float, default=10.0,
                    help="clock base time per game, seconds")
    ap.add_argument("--increment", type=float, default=0.1,
                    help="clock increment per move, seconds")
    ap.add_argument("--move-cap", type=float, default=0.0,
                    help="optional hard cap per move, seconds (0 = off; "
                         "enforced via UCI stop)")
    ap.add_argument("--max-plies", type=int, default=350)
    ap.add_argument("--restart-every", type=int, default=10,
                    help="restart each engine after every N of its games "
                         "(default 10; 0 = never), with the warm-up below")
    ap.add_argument("--warmup-nodes", type=int, default=20000,
                    help="node budget per position of the identical warm-up "
                         "after every engine start (default 20000; 0 = off)")
    ap.add_argument("--no-adjudication", action="store_true",
                    help="disable all adjudication (win/draw by engine "
                         "score agreement and the max-game-length cap); "
                         "every game plays to a natural finish — checkmate, "
                         "stalemate, draw by rule, flag fall, illegal move, "
                         "or crash")
    ap.add_argument("--book-seed", type=int, default=1)
    ap.add_argument("--order-seed", type=int, default=0,
                    help="seed for the play order of games (0 = pick a "
                         "fresh random order per tournament; the chosen "
                         "seed is saved so resuming keeps the same order)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to bind the web UI to (default localhost "
                         "only; use your LAN IP like 192.168.1.20, or "
                         "0.0.0.0 for all interfaces)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    with open(args.engines) as f:
        engines = json.load(f)
    if len(engines) < 2:
        sys.exit("need at least two engines")

    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(root, "tournaments", args.name)
    os.makedirs(os.path.join(out_dir, "games"), exist_ok=True)

    state_fp = os.path.join(out_dir, "state.json")
    saved = None
    if os.path.exists(state_fp):
        with open(state_fp) as f:
            saved = json.load(f)

    # Resolve the play-order seed: reuse the saved one when resuming, honor
    # an explicit --order-seed if given, otherwise pick a fresh random seed
    # so each new tournament plays its games in a different order.
    if saved is not None:
        order_seed = saved["config"].get("order_seed", 0)
    elif args.order_seed:
        order_seed = args.order_seed
    else:
        order_seed = random.SystemRandom().randrange(1, 2 ** 31 - 1)

    cfg = {
        "name": args.name, "engines": engines,
        "iterations": args.iterations, "base_time": args.base_time,
        "increment": args.increment, "move_cap": args.move_cap,
        "max_plies": args.max_plies, "book_seed": args.book_seed,
        "restart_every": args.restart_every,
        "warmup_nodes": args.warmup_nodes,
        "order_seed": order_seed, "adjudicate": not args.no_adjudication,
    }

    games = []
    if saved is not None:
        # Compare only the fields the saved config carries, so tournaments
        # created before order_seed existed still resume cleanly.
        if {k: cfg.get(k) for k in saved["config"]} != saved["config"]:
            sys.exit("tournaments/%s exists with a different config; "
                     "pick a new --name" % args.name)
        games = saved["games"]
        print("resuming: %d games already played" % len(games))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    n = len(engines)
    total = n * (n - 1) * args.iterations
    with STATE_LOCK:
        STATE["name"] = args.name
        STATE["tc"] = "%g+%g%s" % (args.base_time, args.increment,
                                   (" cap %gs" % args.move_cap)
                                   if args.move_cap else "")
        STATE["total_games"] = total
        STATE["config"] = {
            "base_time": args.base_time, "increment": args.increment,
            "move_cap": args.move_cap, "iterations": args.iterations,
            "adjudicate": not args.no_adjudication,
            "max_plies": args.max_plies,
            "engines": [e["name"] for e in engines]}
    save_state(out_dir, cfg, games)

    threading.Thread(target=worker, args=(cfg, out_dir, games),
                     daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(cfg, out_dir, games))
    print("tournament '%s': %d engines, %d games, TC %s (order seed %d)" % (
        args.name, n, total, STATE["tc"], cfg["order_seed"]))
    print("watch at  http://%s:%d" % (
        "127.0.0.1" if args.host == "0.0.0.0" else args.host,
        args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down (state saved; rerun same --name to resume)")


if __name__ == "__main__":
    main()
