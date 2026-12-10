#!/usr/bin/env python3
"""Analyse finished games with Stockfish to see where Zimua plays well,
OK and badly -- and *why* it errs -- so the next improvement can target
the right thing (network/data vs search/pruning vs time management).

Input: PGNs from tournament.py (tournaments/<name>/all.pgn or games/*.pgn,
with cutechess-style "{+0.32/14 1.25s}" move comments and a "book" mark),
from match.py (matches/*.pgn, bare moves), or from GUIs (cutechess,
BanksiaGUI, lichess "[%clk]"/"[%emt]" comments are tolerated).

    .venv/bin/python analyze_games.py tournaments/night1/all.pgn \\
        --report night1-analysis.md --csv night1-moves.csv --epd worst.epd

Every unique position is analysed once by Stockfish (depth or nodes limit)
and cached in SQLite, so re-runs and overlapping inputs are fast and an
interrupted run (Ctrl+C) keeps everything already finished. Needs only
python-chess and the standard library.

Definitions (also printed in the report):
  win%      = 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1)   [lichess]
              cp clamped to +-1000; mate for the mover = 100, mated = 0.
  loss      = win%(before, Stockfish best) - win%(after played move),
              both from the mover's point of view, floored at 0 (0 when
              the played move IS Stockfish's best move).
  classes   = best (played == SF best or loss < 1), excellent (< 2.5),
              good (< 5), inaccuracy (>= 5), mistake (>= 10),
              blunder (>= 15). These are lichess' 0.1/0.2/0.3 thresholds
              on its [-1, 1] winning-chances scale, i.e. 5/10/15 win%
              points; override with --thresholds.
  accuracy  = per move 103.1668 * exp(-0.04354 * loss) - 3.1669 + 1,
              clamped to [0, 100] (lichess' formula incl. its +1
              uncertainty bonus), averaged arithmetically over moves.
  cpl       = max(0, cp_before_best - cp_after), cp clamped to +-1000
              (mates count as +-1000); ACPL is its mean.
"""

import argparse
import asyncio
import csv
import glob
import json
import logging
import math
import os
import queue
import re
import shutil
import signal
import sqlite3
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict

try:
    import chess
    import chess.engine
    import chess.pgn
except ImportError:
    sys.exit("analyze_games.py needs python-chess:\n"
             "  .venv/bin/pip install -r requirements.txt")

try:  # match.py's opening book, to detect the book prefix of its games
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from match import OPENINGS as _MATCH_OPENINGS
    MATCH_BOOK = [line.split() for line in _MATCH_OPENINGS]
except Exception:  # pragma: no cover - book detection just degrades
    MATCH_BOOK = []

# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

CP_CAP = 1000
MATE_CP = 1000                     # a mate counts as this many cp for CPL
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
               chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
DEFAULT_THRESHOLDS = (5.0, 10.0, 15.0)   # inaccuracy, mistake, blunder
CLASSES = ("best", "excellent", "good", "inaccuracy", "mistake", "blunder")
TACTICAL_SWING = 2                 # material points (P=1 N=B=3 R=5 Q=9)
PV_WINDOW = 8                      # plies of the PV inspected for swings
PV_WINDOW_MAX = 12                 # ... extended while captures/checks go on
MISJUDGED_CP = 150                 # engine optimism flagged above this
SHORT_THINK = 1.0 / 3.0            # of the player's median think in a game
OPENING_PLIES = 20                 # plies after the book counted as opening
TACTICAL_KINDS = ("allows mate", "drops material", "misses mate",
                  "misses material")


def win_pct(cp=None, mate=None):
    """Win probability (0..100) for the side the score belongs to."""
    if mate is not None:
        if mate > 0:
            return 100.0
        if mate < 0:
            return 0.0
        return 0.0  # mate 0: side to move is mated
    cp = max(-CP_CAP, min(CP_CAP, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def cp_value(cp=None, mate=None):
    """Score as clamped centipawns (mates -> +-MATE_CP)."""
    if mate is not None:
        return MATE_CP if mate > 0 else -MATE_CP
    return max(-CP_CAP, min(CP_CAP, cp))


def engine_cp(score, scale=1.0):
    """An engine's own (cp, mate) score on Stockfish's centipawn scale.

    Zimua's scores are deliberately smaller than Stockfish's (NNUE nets
    are trained with --cp-scale 0.75, and the hand-crafted eval is on a
    similar scale), so comparing them raw overstates the gap. Dividing by
    the engine's scale puts them on Stockfish's scale; mates are unscaled.
    """
    cp, mate = score
    if mate is not None:
        return cp_value(cp, mate)
    return cp_value(cp / scale, None)


def neg(score):
    """Flip a (cp, mate) score to the other side's point of view."""
    cp, mate = score
    return (None if cp is None else -cp, None if mate is None else -mate)


def move_accuracy(loss):
    raw = 103.1668100711649 * math.exp(-0.04354415386753951 * loss) \
        - 3.166924740191411
    return max(0.0, min(100.0, raw + 1.0))


def classify(loss, is_best, thresholds=DEFAULT_THRESHOLDS):
    inacc, mistake, blunder = thresholds
    if is_best or loss < 1.0:
        return "best"
    if loss >= blunder:
        return "blunder"
    if loss >= mistake:
        return "mistake"
    if loss >= inacc:
        return "inaccuracy"
    if loss < 2.5:
        return "excellent"
    return "good"


_SCORE_RE = re.compile(
    r"^([+-]?)(?:(\d+(?:\.\d+)?)|M(\d+))(?:/(\d+))?$")
_TIME_RE = re.compile(r"^(\d+(?:\.\d+)?)s$")
_CMD_RE = re.compile(r"\[%\s*(\w+)\s+([^\]]*)\]")


def _hms(text):
    parts = text.strip().split(":")
    try:
        secs = 0.0
        for p in parts:
            secs = secs * 60 + float(p)
        return secs
    except ValueError:
        return None


def parse_comment(text):
    """Parse a move comment.

    Returns {"book": bool, "score": (cp, mate) | None, "depth": int | None,
    "time": float seconds | None}. The score is from the MOVER's point of
    view, as tournament.py / cutechess write it ("+0.32/14 1.25s",
    "-M3/20 0.50s", "+0.30/7", "-20.00 0.30s"). BanksiaGUI-style
    "+0.2/8 8209 107674" (score/depth, time in ms, nodes) is accepted too.
    "[%emt 0:00:01.2]" gives the think time; other "[%...]" commands
    (clk, eval, ...) are ignored.
    """
    out = {"book": False, "score": None, "depth": None, "time": None}
    if not text:
        return out
    for name, arg in _CMD_RE.findall(text):
        if name == "emt":
            out["time"] = _hms(arg)
    text = _CMD_RE.sub(" ", text).strip()
    low = text.lower()
    if low == "book" or low.startswith("book ") or low.startswith("book,") \
            or low.startswith("book;"):
        out["book"] = True
        return out
    tokens = text.replace(",", " ").replace(";", " ").split()
    if not tokens:
        return out
    m = _SCORE_RE.match(tokens[0])
    rest = tokens[1:]
    if m:
        sign = -1 if m.group(1) == "-" else 1
        if m.group(3) is not None:
            out["score"] = (None, sign * int(m.group(3)))
        else:
            out["score"] = (int(round(sign * float(m.group(2)) * 100)), None)
        if m.group(4):
            out["depth"] = int(m.group(4))
    else:
        rest = tokens
    for i, tok in enumerate(rest):
        t = _TIME_RE.match(tok)
        if t:
            out["time"] = float(t.group(1))
            break
    else:
        # BanksiaGUI: "<score>/<depth> <ms> <nodes>"
        if m and len(rest) >= 2 and rest[0].isdigit() and rest[1].isdigit() \
                and out["time"] is None:
            out["time"] = int(rest[0]) / 1000.0
    return out


def material(board, color):
    """Material balance (P=1 N=B=3 R=5 Q=9) from `color`'s point of view."""
    total = 0
    for pt, v in PIECE_VALUE.items():
        if v:
            total += v * (len(board.pieces(pt, color))
                          - len(board.pieces(pt, not color)))
    return total


def line_end_material(board, pv, color, window=PV_WINDOW,
                      window_max=PV_WINDOW_MAX, lookup=None, missing=None):
    """Material for `color` after following `pv` (uci list) from `board`
    for `window` plies, extended up to `window_max` while the last move
    was a capture or the side to move is in check (so an exchange is not
    cut in half). Illegal PV moves stop the walk.

    Stockfish often returns PVs shorter than the window (hash cut-offs),
    which can end in the middle of a combination. If `lookup(key)` is
    given, a PV that runs out early is continued with the PV of the
    analysed end position; end positions that are not analysed yet are
    recorded in `missing` ({key: fen}) so the caller can analyse them."""
    b = board.copy(stack=False)
    n = 0
    last_capture = False
    pv, i = list(pv), 0
    while n < window_max:
        if n >= window and not (last_capture or b.is_check()):
            break
        if i >= len(pv):
            if lookup is None or b.is_game_over():
                break
            ext = lookup(pos_key(b))
            if ext is None:
                if missing is not None:
                    missing[pos_key(b)] = b.fen()
                break
            if not ext.get("pv"):
                break
            pv, i = ext["pv"], 0
        uci = pv[i]
        i += 1
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in b.legal_moves:
            break
        last_capture = b.is_capture(mv)
        b.push(mv)
        n += 1
    return material(b, color)


def material_swing(board_before, played, best_pv, played_pv, lookup=None,
                   missing=None):
    """Return (drops, misses): material the mover loses vs. the position
    before the move along SF's PV after the played move, and material the
    best line ends up with over the played line. Only `misses` decides
    whether an error is tactical (see _causes): if material is lost
    whatever the mover does, `drops` is large for the best move too."""
    color = board_before.turn
    base = material(board_before, color)
    after = board_before.copy(stack=False)
    after.push(played)
    played_end = line_end_material(after, played_pv, color, lookup=lookup,
                                   missing=missing)
    best_end = line_end_material(board_before, best_pv, color,
                                 window=PV_WINDOW + 1,
                                 window_max=PV_WINDOW_MAX + 1,
                                 lookup=lookup, missing=missing) \
        if best_pv else base
    return base - played_end, best_end - played_end


def rise_depth(win_ref, depth_wins):
    """Mirror of detection_depth for the position BEFORE the move:
    depth_wins is [(depth, mover_win%)] of Stockfish's best line; returns
    the smallest depth from which it stays at least half-way up from
    `win_ref` (the played move's final win%) to its final value. None if
    the best line is not better than win_ref."""
    if not depth_wins:
        return None
    depth_wins = sorted(depth_wins)
    rise = depth_wins[-1][1] - win_ref
    if rise <= 0:
        return None
    thr = win_ref + rise / 2.0
    found = None
    for d, w in reversed(depth_wins):
        if w >= thr:
            found = d
        else:
            break
    return found


def detection_depth(win_ref, depth_wins):
    """Smallest SF depth from which the loss stays visible: depth_wins is
    [(depth, mover_win%)] for the position after the move; the loss is
    'visible' at depth d when win% <= win_ref - drop/2, where drop is the
    final (deepest) drop. None if there is no drop."""
    if not depth_wins:
        return None
    depth_wins = sorted(depth_wins)
    drop = win_ref - depth_wins[-1][1]
    if drop <= 0:
        return None
    thr = win_ref - drop / 2.0
    found = None
    for d, w in reversed(depth_wins):
        if w <= thr:
            found = d
        else:
            break
    return found


def game_phase(board, plies_after_book):
    n = chess.popcount(board.occupied)
    queens = board.queens
    if n <= 12 or (not queens and n <= 14):
        return "endgame"
    if plies_after_book < OPENING_PLIES:
        return "opening"
    return "middlegame"


def nnue_bucket(board):
    n = chess.popcount(board.occupied)
    return max(0, min(7, (n - 2) // 4))


def pos_key(board):
    """Cache key: FEN without the move counters (legal e.p. only)."""
    return board.epd()


def book_prefix_len(moves_uci, book=None, partner=None):
    """Length of the longest match.py OPENINGS line the game starts with.

    match.py plays each opening twice (Rounds 2k-1 and 2k, colours
    swapped) and does not record which line it used. Some OPENINGS lines
    are prefixes of longer ones, so if the engines happened to continue
    along a longer book line, the longest match would count their own
    moves as book. With `partner` (the other game of the pair) only lines
    that BOTH games start with are considered, which removes most of that
    ambiguity (it remains only if both games followed the longer line)."""
    book = MATCH_BOOK if book is None else book
    best = 0
    for line in book:
        if len(line) > best and moves_uci[:len(line)] == line and \
                (partner is None or partner[:len(line)] == line):
            best = len(line)
    return best


def _match_pairs(games):
    """{index: partner index} for consecutive games that look like a
    match.py pair: Rounds 2k-1 / 2k with the players' colours swapped."""
    out = {}
    for i in range(len(games) - 1):
        a, b = games[i].headers, games[i + 1].headers
        try:
            ra, rb = int(a.get("Round", "")), int(b.get("Round", ""))
        except ValueError:
            continue
        if ra % 2 == 1 and rb == ra + 1 and a.get("White") == b.get("Black") \
                and a.get("Black") == b.get("White"):
            out[i], out[i + 1] = i + 1, i
    return out


# ---------------------------------------------------------------------------
# PGN loading
# ---------------------------------------------------------------------------

def expand_inputs(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "*.pgn")))
            if not found:
                found = sorted(glob.glob(os.path.join(p, "games", "*.pgn")))
            files.extend(found)
        elif any(c in p for c in "*?["):
            files.extend(sorted(glob.glob(p)))
        elif os.path.exists(p):
            files.append(p)
        else:
            print("warning: %s not found" % p, file=sys.stderr)
    seen, out = set(), []
    for f in files:
        a = os.path.abspath(f)
        if a not in seen:
            seen.add(a)
            out.append(f)
    return out


def load_games(files, players_re, skip_plies):
    """Parse all games; return (games, moves) where moves are the analysed
    moves of the selected players (dicts)."""
    games, moves = [], []
    logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)  # we warn
    for path in files:
        try:
            fh = open(path, encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            print("warning: cannot read %s: %s" % (path, exc), file=sys.stderr)
            continue
        raw = []
        with fh:
            while True:
                try:
                    game = chess.pgn.read_game(fh)
                except Exception as exc:  # pragma: no cover
                    print("warning: %s: unreadable game after #%d: %s"
                          % (path, len(raw), exc), file=sys.stderr)
                    break
                if game is None:
                    break
                raw.append(game)
                if len(raw) % 200 == 0:
                    print("  reading %s: %d games" % (path, len(raw)),
                          file=sys.stderr, flush=True)
        pairs = _match_pairs(raw)
        for i, game in enumerate(raw):
            partner = raw[pairs[i]] if i in pairs else None
            g = _load_game(game, path, i + 1, players_re, skip_plies,
                           partner)
            raw[i] = None  # free the parsed tree as we go
            if g is None:
                continue
            games.append(g)
            moves.extend(g["moves"])
            if len(games) % 200 == 0:
                print("  loaded %d games, %d moves" % (len(games), len(moves)),
                      file=sys.stderr, flush=True)
    return games, moves


def _mainline_uci(game):
    return [mv.uci() for mv in game.mainline_moves()] if game else None


def _load_game(game, path, idx, players_re, skip_plies, partner=None):
    hdr = game.headers
    where = "%s game %d" % (os.path.basename(path), idx)
    if game.errors:
        print("warning: skipping %s: %s" % (where, game.errors[0]),
              file=sys.stderr)
        return None
    try:
        board = game.board()
    except Exception as exc:
        print("warning: skipping %s: bad start position: %s" % (where, exc),
              file=sys.stderr)
        return None
    nodes = list(game.mainline())
    if not nodes:
        print("warning: skipping %s: no moves" % where, file=sys.stderr)
        return None
    infos = [parse_comment(n.comment) for n in nodes]
    has_evals = any(i["score"] is not None or i["time"] is not None
                    for i in infos)
    book_mark = -1
    for i, info in enumerate(infos):
        if info["book"]:
            book_mark = i
        elif info["score"] is not None or info["time"] is not None:
            break
    standard = board.fen() == chess.STARTING_FEN
    if skip_plies is not None:
        book = skip_plies
    elif book_mark >= 0:
        book = book_mark + 1
    elif not has_evals and standard:
        pm = None
        if partner is not None and not partner.errors and \
                partner.headers.get("FEN") is None:
            pm = _mainline_uci(partner)
        book = book_prefix_len([n.move.uci() for n in nodes], partner=pm)
    else:
        book = 0
    white, black = hdr.get("White", "?"), hdr.get("Black", "?")
    sel = {chess.WHITE: bool(players_re.search(white)),
           chess.BLACK: bool(players_re.search(black))}
    g = {"file": path, "index": idx, "white": white, "black": black,
         "result": hdr.get("Result", "*"), "round": hdr.get("Round", "?"),
         "termination": hdr.get("Termination", ""),
         "plies": len(nodes), "book": book, "has_evals": has_evals,
         "selected": sel, "moves": []}
    start_ply = board.ply()
    key = None  # pos_key(board) when already known (FEN building is slow)
    for i, node in enumerate(nodes):
        mv = node.move
        if i >= book and sel[board.turn]:
            info = infos[i]
            if key is None:
                key = pos_key(board)
            m = {
                "game": g, "i": i, "ply": board.ply() + 1,  # 1-based
                "move_no": board.fullmove_number, "side": board.turn,
                "player": white if board.turn == chess.WHITE else black,
                "fen": _fen(board, key), "key_before": key,
                "move": mv, "uci": mv.uci(), "san": board.san(mv),
                "phase": game_phase(board, i - book),
                "pieces": chess.popcount(board.occupied),
                "bucket": nnue_bucket(board), "in_check": board.is_check(),
                "capture": board.is_capture(mv),
                "gives_check": board.gives_check(mv),
                "eng_score": info["score"], "eng_depth": info["depth"],
                "eng_time": info["time"],
            }
            # Work on the game board itself: copy(stack=True) per ply made
            # loading quadratic in game length.
            board.push(mv)
            key = pos_key(board)
            m.update(key_after=key, fen_after=_fen(board, key),
                     terminal_after=_terminal_score(board))
            g["moves"].append(m)
            continue
        board.push(mv)
        key = None
    g["start_ply"] = start_ply
    return g


def _fen(board, key):
    """board.fen() from its already computed pos_key (same e.p. rule)."""
    return "%s %d %d" % (key, board.halfmove_clock, board.fullmove_number)


MATED = "mated"   # terminal_after: the move just played gave checkmate


def _terminal_score(after):
    """For a finished position after a move: (0, None) for a draw, or
    MATED when the move delivered checkmate (the mover wins); None if the
    game goes on. Draws by repetition / 50 moves count."""
    # Not outcome(claim_draw=True): python-chess then also reports a draw
    # when a repetition / 50-move draw could merely be *reached* by the
    # next move, which would score live positions as 0.00.
    outcome = after.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return (0, None)
        return MATED  # side to move is checkmated: the mover won
    if after.is_repetition(3) or after.halfmove_clock >= 100:
        return (0, None)
    return None


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class Cache:
    def __init__(self, path):
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS evals (key TEXT, "
                        "lim TEXT, sf TEXT, data TEXT, "
                        "PRIMARY KEY (key, lim, sf))")
        self.db.commit()
        self.pending = 0

    def get_many(self, keys, lim, sf):
        out = {}
        keys = list(keys)
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = "SELECT key, data FROM evals WHERE lim=? AND sf=? AND key IN " \
                "(%s)" % ",".join("?" * len(chunk))
            for k, d in self.db.execute(q, [lim, sf] + chunk):
                out[k] = json.loads(d)
        return out

    def put(self, key, lim, sf, data):
        self.db.execute("INSERT OR REPLACE INTO evals VALUES (?,?,?,?)",
                        (key, lim, sf, json.dumps(data)))
        self.pending += 1

    def commit(self):
        if self.pending:
            self.db.commit()
            self.pending = 0

    def close(self):
        self.commit()
        self.db.close()


# ---------------------------------------------------------------------------
# Stockfish workers
# ---------------------------------------------------------------------------

def open_engine(path, hash_mb):
    eng = chess.engine.SimpleEngine.popen_uci([path], setpgrp=True)
    opts = {}
    if "Threads" in eng.options:
        opts["Threads"] = 1
    if "Hash" in eng.options:
        opts["Hash"] = hash_mb
    eng.configure(opts)
    return eng


def analyse_fen(engine, fen, limit):
    """One search; returns the final score/best/pv plus the score at every
    completed iteration depth (side-to-move point of view)."""
    board = chess.Board(fen)
    per_depth = {}
    final, pv, depth = None, [], 0
    with engine.analysis(board, limit, game=object()) as an:
        for info in an:
            if "score" not in info or "depth" not in info:
                continue
            if info.get("lowerbound") or info.get("upperbound"):
                continue
            s = info["score"].pov(board.turn)
            sc = (s.score(), s.mate())
            per_depth[info["depth"]] = sc
            final, depth = sc, info["depth"]
            if info.get("pv"):
                pv = [m.uci() for m in info["pv"][:PV_WINDOW_MAX + 2]]
        bm = an.wait()
    if final is None:  # no exact score streamed; ask once more plainly
        info = engine.analyse(board, limit)
        s = info["score"].pov(board.turn)
        final, depth = (s.score(), s.mate()), info.get("depth", 0)
        pv = [m.uci() for m in info.get("pv", [])[:PV_WINDOW_MAX + 2]]
        per_depth[depth] = final
    best = bm.move.uci() if bm and bm.move else (pv[0] if pv else None)
    if best and (not pv or pv[0] != best):
        pv = [best]
    return {"cp": final[0], "mate": final[1], "best": best, "pv": pv,
            "depth": depth,
            "by_depth": [[d, c, m] for d, (c, m) in sorted(per_depth.items())]}


def run_analysis(todo, sf_path, limit, lim_key, sf_id, workers, hash_mb,
                 cache, results):
    """Analyse {key: fen} with `workers` Stockfish processes, storing into
    `results` and the cache. Returns (n_done, seconds, interrupted)."""
    total = len(todo)
    if not total:
        return 0, 0.0, False
    task_q, res_q = queue.Queue(), queue.Queue()
    for item in todo.items():
        task_q.put(item)
    stop = threading.Event()
    workers = max(1, min(workers, total))

    live = {}  # thread id -> engine, so a second Ctrl+C can kill them
    started = []  # one entry per engine that ever started

    def work():
        try:
            eng = open_engine(sf_path, hash_mb)
        except Exception as exc:
            res_q.put(("__error__", "cannot start Stockfish: %s" % exc))
            return
        started.append(1)
        live[threading.get_ident()] = eng
        try:
            while not stop.is_set():
                try:
                    key, fen = task_q.get_nowait()
                except queue.Empty:
                    break
                for attempt in (1, 2):
                    try:
                        res_q.put((key, analyse_fen(eng, fen, limit)))
                        break
                    except (chess.engine.EngineError,
                            chess.engine.EngineTerminatedError) as exc:
                        try:
                            eng.close()
                        except Exception:
                            pass
                        if stop.is_set():
                            return
                        try:
                            eng = open_engine(sf_path, hash_mb)
                        except Exception as exc2:
                            # this worker is done; the others go on
                            res_q.put(("__warn__", "Stockfish worker could "
                                       "not restart (%s); stopping it"
                                       % exc2))
                            task_q.put((key, fen))  # let another try it
                            res_q.put(("__dead__", None))
                            return
                        live[threading.get_ident()] = eng
                        if attempt == 2:
                            res_q.put(("__warn__", "Stockfish failed on %s: %s"
                                       % (fen, exc)))
                            res_q.put((key, None))
        finally:
            try:
                eng.quit()
            except Exception:
                try:
                    eng.close()
                except Exception:
                    pass

    threads = [threading.Thread(target=work, daemon=True)
               for _ in range(workers)]
    for t in threads:
        t.start()
    t0 = last_print = last_commit = time.time()
    done = 0
    interrupted = False
    errors = []

    def handle(key, res):
        nonlocal done
        if key == "__error__":
            # fatal only if no engine is running at all (checked below)
            errors.append(res)
            print("warning: " + res, file=sys.stderr)
            return
        if key == "__dead__":
            return
        if key == "__warn__":
            print("warning: " + res, file=sys.stderr)
            return
        done += 1
        if res is not None:
            results[key] = res
            cache.put(key, lim_key, sf_id, res)

    try:
        while done < total:
            try:
                key, res = res_q.get(timeout=0.5)
                handle(key, res)
            except queue.Empty:
                if not any(t.is_alive() for t in threads) and res_q.empty():
                    break
            now = time.time()
            if now - last_commit > 5:
                cache.commit()
                last_commit = now
            if now - last_print > 2 or done == total:
                last_print = now
                rate = done / max(1e-9, now - t0)
                eta = (total - done) / rate if rate > 0 else 0
                print("  analysed %d/%d positions  %.1f pos/s  ETA %s"
                      % (done, total, rate, _fmt_secs(eta)),
                      file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: finishing running searches, keeping results "
              "(Ctrl+C again to stop at once)", file=sys.stderr, flush=True)
        stop.set()
        while not task_q.empty():
            try:
                task_q.get_nowait()
            except queue.Empty:
                break
    except BaseException:
        stop.set()
        cache.commit()
        raise
    stop.set()

    def drain():
        while True:
            try:
                key, res = res_q.get_nowait()
            except queue.Empty:
                break
            if key not in ("__error__", "__warn__", "__dead__"):
                handle(key, res)

    try:
        deadline = time.time() + 60
        while any(t.is_alive() for t in threads) and time.time() < deadline:
            drain()
            for t in threads:
                t.join(timeout=0.2)
    except KeyboardInterrupt:
        # second Ctrl+C: abandon the running searches, keep what finished
        interrupted = True
        for eng in list(live.values()):
            try:
                os.kill(eng.protocol.transport.get_pid(), 9)
            except Exception:
                pass
    finally:
        drain()
        cache.commit()
    if errors and not started:
        raise SystemExit(errors[0])
    if done < total and not interrupted:
        print("warning: only %d of %d positions analysed (Stockfish workers "
              "failed); results are partial -- rerun to complete"
              % (done, total), file=sys.stderr)
        interrupted = True  # report as partial
    return done, time.time() - t0, interrupted


def _fmt_secs(s):
    s = int(s)
    if s >= 3600:
        return "%dh%02dm" % (s // 3600, s % 3600 // 60)
    if s >= 60:
        return "%dm%02ds" % (s // 60, s % 60)
    return "%ds" % s


# ---------------------------------------------------------------------------
# Per-move evaluation
# ---------------------------------------------------------------------------

def evaluate_moves(moves, evals, thresholds, missing=None,
                   engine_scale=1.0):
    """Fill in per-move metrics; returns the moves that could be scored.
    Positions needed to extend short PVs are added to `missing`."""
    out = []
    for m in moves:
        before = evals.get(m["key_before"])
        if before is None:
            continue
        mates = m["terminal_after"] == MATED
        if mates:
            # The mover delivered mate: the best possible result. (Not
            # neg((None, 0)) -- mate 0 has no sign, so it would read as
            # the mover being mated.)
            after_sc = (None, 1)
            after = None
        elif m["terminal_after"] is not None:
            after_sc = neg(m["terminal_after"])  # draw: (0, None)
            after = None
        else:
            after = evals.get(m["key_after"])
            if after is None:
                continue
            after_sc = neg((after["cp"], after["mate"]))
        best_sc = (before["cp"], before["mate"])
        is_best = before["best"] == m["uci"] or mates
        w_before = win_pct(*best_sc)
        w_after = win_pct(*after_sc)
        loss = 0.0 if is_best else max(0.0, w_before - w_after)
        cpl = 0 if is_best else max(0, cp_value(*best_sc) - cp_value(*after_sc))
        m.update(sf_best=before["best"], sf_before=best_sc, sf_after=after_sc,
                 mates=mates,
                 win_before=w_before, win_after=w_after, loss=loss, cpl=cpl,
                 accuracy=move_accuracy(loss),
                 cls=classify(loss, is_best, thresholds), causes=[],
                 tactical=None, detect_depth=None, gap=None,
                 short_think=None, horizon=None)
        # Building a Board from FEN is the slow part here: do it only for
        # errors, and the SAN of SF's move only once per move.
        board = None
        if m.get("_san_of") != before["best"]:
            board = chess.Board(m["fen"])
            try:
                m["sf_best_san"] = board.san(
                    chess.Move.from_uci(before["best"])) \
                    if before["best"] else ""
            except Exception:
                m["sf_best_san"] = before["best"] or ""
            m["_san_of"] = before["best"]
        # engine optimism: its own score for its move vs SF after the move
        if m["eng_score"] is not None:
            m["gap"] = engine_cp(m["eng_score"], engine_scale) \
                - cp_value(*after_sc)
        if m["cls"] in ("mistake", "blunder"):
            if board is None:
                board = chess.Board(m["fen"])
            _causes(m, board, before, after, evals.get, missing)
        out.append(m)
    _short_thinks(out)
    return out


def _causes(m, board, before, after, lookup=None, missing=None):
    causes = m["causes"]
    played_pv = after["pv"] if after else []
    drops, misses = material_swing(board, m["move"], before["pv"], played_pv,
                                   lookup, missing)
    allows_mate = m["sf_after"][1] is not None and m["sf_after"][1] < 0
    misses_mate = m["sf_before"][1] is not None and m["sf_before"][1] > 0 \
        and not (m["sf_after"][1] is not None and m["sf_after"][1] > 0)
    # Material is judged against Stockfish's best line, not against the
    # material before the move: if every move loses material (trapped
    # piece, exchange in progress) that is not the error. "drops" = the
    # played line also ends below the starting material, "misses" = it
    # does not, but the best line would have won material.
    if allows_mate:
        m["tactical"] = "allows mate"
    elif misses >= TACTICAL_SWING and drops >= TACTICAL_SWING:
        m["tactical"] = "drops material"
    elif misses_mate:
        m["tactical"] = "misses mate"
    elif misses >= TACTICAL_SWING:
        m["tactical"] = "misses material"
    if m["tactical"]:
        causes.append("tactical (%s)" % m["tactical"])
        # Detection depth, the larger of two probes:
        #  after side  -- from which depth SF's score after the played move
        #                 stays half-way down (sees the refutation);
        #  before side -- from which depth SF's best line before the move
        #                 stays half-way up from the played move's value
        #                 (finds the better move). For "misses ..." errors
        #                 the after side is often flat from depth 1; the
        #                 before side is what Zimua's search had to see.
        dds = []
        if after and after.get("by_depth"):
            dw = [(d + 1, win_pct(*neg((c, mt))))
                  for d, c, mt in after["by_depth"]]
            dds.append(detection_depth(m["win_before"], dw))
        if before.get("by_depth"):
            bw = [(d, win_pct(c, mt)) for d, c, mt in before["by_depth"]]
            dds.append(rise_depth(m["win_after"], bw))
        dds = [d for d in dds if d is not None]
        if dds:
            dd = max(dds)
            m["detect_depth"] = dd
            if dd is not None:
                ed = m["eng_depth"]
                if ed:
                    m["horizon"] = "within own depth" if dd <= ed \
                        else "beyond horizon"
                    causes.append("%s (SF d%d vs own d%d)"
                                  % (m["horizon"], dd, ed))
                else:
                    causes.append("SF sees it at d%d" % dd)
    else:
        causes.append("positional")
    if m["gap"] is not None and m["gap"] > MISJUDGED_CP:
        causes.append("misjudged (%+.2f)" % (m["gap"] / 100.0))


def _short_thinks(moves):
    by_game = defaultdict(list)
    for m in moves:
        if m["eng_time"] is not None:
            by_game[(id(m["game"]), m["side"])].append(m)
    for ms in by_game.values():
        med = statistics.median(x["eng_time"] for x in ms)
        for x in ms:
            x["short_think"] = med > 0 and x["eng_time"] < med * SHORT_THINK
            if x["short_think"] and x["cls"] in ("mistake", "blunder"):
                x["causes"].append("short think")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _rate(n, d):
    return 100.0 * n / d if d else 0.0


def summarize(ms):
    n = len(ms)
    c = Counter(m["cls"] for m in ms)
    s = {"moves": n, "counts": c,
         "accuracy": statistics.fmean(m["accuracy"] for m in ms) if n else 0,
         "acpl": statistics.fmean(m["cpl"] for m in ms) if n else 0,
         "best": _rate(c["best"], n),
         "inacc100": _rate(c["inaccuracy"], n),
         "mist100": _rate(c["mistake"], n),
         "blund100": _rate(c["blunder"], n),
         "err100": _rate(c["mistake"] + c["blunder"], n)}
    times = [m["eng_time"] for m in ms if m["eng_time"] is not None]
    depths = [m["eng_depth"] for m in ms if m["eng_depth"]]
    s["avg_time"] = statistics.fmean(times) if times else None
    s["avg_depth"] = statistics.fmean(depths) if depths else None
    gaps = [m["gap"] for m in ms if m["gap"] is not None]
    s["gap_mean"] = statistics.fmean(gaps) if gaps else None
    s["gap_abs"] = statistics.fmean(abs(g) for g in gaps) if gaps else None
    return s


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def _f(x, fmt="%.1f"):
    return "-" if x is None else fmt % x


def build_report(games, scored, args, stats):
    L = []
    players = sorted({m["player"] for m in scored})
    L.append("# Game analysis\n")
    L.append("Inputs: %s  \nStockfish: %s, %s, %d workers  \n"
             "Games: %d parsed; analysed moves: %d (book moves excluded)  \n"
             "Engine scores compared at scale %g (own cp / %g)"
             % (", ".join(args.inputs), stats["sf_id"], stats["lim_key"],
                args.workers, len(games), len(scored), args.engine_scale,
                args.engine_scale))
    note = ""
    if stats["interrupted"] or stats["unanalysed"]:
        note = ("  \n**Partial results** (interrupted or Stockfish failed): "
                "%d positions not analysed, %d moves not scored; rerun to "
                "complete." % (stats["unanalysed"], stats["unscored"]))
    if stats["analysed"] and stats["secs"] > 0:
        L.append("Throughput: %d positions analysed in %s (%.1f pos/s), "
                 "%d from cache.%s\n"
                 % (stats["analysed"], _fmt_secs(stats["secs"]),
                    stats["analysed"] / stats["secs"], stats["cached"], note))
    else:
        L.append("All %d positions from cache.%s\n" % (stats["cached"], note))
    by_player = defaultdict(list)
    for m in scored:
        by_player[m["player"]].append(m)
    games_of = Counter()
    for g in games:
        for col, name in ((chess.WHITE, g["white"]), (chess.BLACK, g["black"])):
            if g["selected"][col]:
                games_of[name] += 1

    L.append("## Comparison\n")
    rows = []
    for p in players:
        s = summarize(by_player[p])
        errs = [m for m in by_player[p] if m["cls"] in ("mistake", "blunder")]
        tac = sum(1 for m in errs if m["tactical"])
        rows.append([p, games_of[p], s["moves"], _f(s["accuracy"]),
                     _f(s["acpl"]), _f(s["best"]), _f(s["inacc100"], "%.2f"),
                     _f(s["mist100"], "%.2f"), _f(s["blund100"], "%.2f"),
                     "%.0f%%" % _rate(tac, len(errs)) if errs else "-",
                     _f(s["avg_depth"]), _f(s["avg_time"], "%.2f")])
    L.append(_table(["player", "games", "moves", "accuracy", "ACPL", "best %",
                     "inacc/100", "mistakes/100", "blunders/100",
                     "tactical errors", "avg depth", "avg time s"], rows))
    L.append("")

    for p in players:
        ms = by_player[p]
        s = summarize(ms)
        L.append("## %s\n" % p)
        L.append("%d games, %d analysed moves. Accuracy **%.1f**, ACPL "
                 "**%.0f**, best-move rate **%.1f%%**, mistakes+blunders "
                 "**%.2f** per 100 moves."
                 % (games_of[p], s["moves"], s["accuracy"], s["acpl"],
                    s["best"], s["err100"]))
        if s["avg_time"] is not None or s["avg_depth"] is not None:
            L.append("Average think %s s, average depth %s."
                     % (_f(s["avg_time"], "%.2f"), _f(s["avg_depth"])))
        if s["gap_mean"] is not None:
            L.append("Engine optimism (own score minus SF score after its "
                     "move): mean %+.2f, mean |gap| %.2f pawns."
                     % (s["gap_mean"] / 100.0, s["gap_abs"] / 100.0))
        L.append("")
        L.append("### Move classes\n")
        L.append(_table(["class", "count", "per 100 moves"],
                        [[c, s["counts"][c], "%.2f" % _rate(s["counts"][c],
                                                            s["moves"])]
                         for c in CLASSES]))
        L.append("")
        for title, keyf, order in (
                ("By phase", lambda m: m["phase"],
                 ["opening", "middlegame", "endgame"]),
                ("By NNUE bucket (pieces incl. kings)", lambda m: m["bucket"],
                 list(range(8)))):
            L.append("### %s\n" % title)
            grp = defaultdict(list)
            for m in ms:
                grp[keyf(m)].append(m)
            rows = []
            for k in order:
                if not grp.get(k):
                    continue
                gs = summarize(grp[k])
                label = k if not isinstance(k, int) else \
                    "%d (%d-%d)" % (k, 4 * k + 2, 4 * k + 5 if k < 7 else 32)
                rows.append([label, gs["moves"], _f(gs["accuracy"]),
                             _f(gs["acpl"]), _f(gs["best"]),
                             _f(gs["inacc100"], "%.2f"),
                             _f(gs["mist100"], "%.2f"),
                             _f(gs["blund100"], "%.2f")])
            L.append(_table([title.split()[1] if title.startswith("By p")
                             else "bucket", "moves", "accuracy", "ACPL",
                             "best %", "inacc/100", "mistakes/100",
                             "blunders/100"], rows))
            L.append("")
        errs = [m for m in ms if m["cls"] in ("mistake", "blunder")]
        L.append("### Causes of mistakes and blunders (%d)\n" % len(errs))
        if errs:
            cc = Counter()
            for m in errs:
                cc["tactical" if m["tactical"] else "positional"] += 1
                if m["tactical"]:
                    cc["  tactical: " + m["tactical"]] += 1
                if m.get("horizon"):
                    cc["  horizon: " + m["horizon"]] += 1
                if m["gap"] is not None and m["gap"] > MISJUDGED_CP:
                    cc["misjudged (optimism > %.1f)" % (MISJUDGED_CP / 100)] \
                        += 1
                if m["short_think"]:
                    cc["short think"] += 1
            order = ["tactical"] + ["  tactical: " + t for t in TACTICAL_KINDS] \
                + ["  horizon: within own depth", "  horizon: beyond horizon",
                   "positional"]
            order += sorted(k for k in cc if k not in order)
            rows = [[k.replace("  ", "&nbsp;&nbsp;"), cc[k],
                     "%.0f%%" % _rate(cc[k], len(errs))]
                    for k in order if cc.get(k)]
            L.append(_table(["cause", "count", "% of errors"], rows))
            dds = [m["detect_depth"] for m in errs
                   if m["detect_depth"] is not None]
            if dds:
                L.append("\nSF detection depth of tactical errors: median %g, "
                         "range %d-%d." % (statistics.median(dds), min(dds),
                                          max(dds)))
            timed = [m for m in ms if m["short_think"] is not None]
            if timed:
                st = [m for m in timed if m["short_think"]]
                nt = [m for m in timed if not m["short_think"]]
                L.append("\nMistakes+blunders per 100 moves: short thinks "
                         "%.2f (%d moves) vs normal %.2f (%d moves)."
                         % (summarize(st)["err100"] if st else 0, len(st),
                            summarize(nt)["err100"] if nt else 0, len(nt)))
        L.append("")

    worst = sorted(scored, key=lambda m: (-m["loss"], -m["cpl"]))
    worst = [m for m in worst if m["loss"] > 0][:args.top]
    L.append("## Worst %d moves\n" % len(worst))
    rows = []
    for m in worst:
        g = m["game"]
        rows.append([
            "%s #%d %s-%s" % (os.path.basename(g["file"]), g["index"],
                              g["white"], g["black"]),
            "%d%s" % (m["move_no"], "." if m["side"] else "..."),
            "`%s`" % m["fen"], m["san"], m["sf_best_san"],
            "%.1f" % m["loss"], m["cpl"], m["cls"],
            "; ".join(m["causes"]) or "-",
            _score_str(m["eng_score"]) + ("/%d" % m["eng_depth"]
                                          if m["eng_depth"] else ""),
            _after_str(m)])
    L.append(_table(["game", "move", "FEN", "played", "SF best", "loss %",
                     "cpl", "class", "cause", "own score/depth",
                     "SF after"], rows))
    L.append("")
    L.append(DEFINITIONS)
    return "\n".join(L), worst, by_player, games_of


def _score_str(sc):
    if sc is None:
        return "-"
    cp, mate = sc
    if mate is not None:
        return "%sM%d" % ("+" if mate > 0 else "-", abs(mate))
    return "%+.2f" % (cp / 100.0)


def _after_str(m):
    return "#" if m.get("mates") else _score_str(m["sf_after"])


DEFINITIONS = """## How to read this

- **win%** = 50 + 50*(2/(1+exp(-0.00368208*cp)) - 1) (lichess), cp clamped to
  +-1000, mates 100/0. **loss** = win% of the position before the move with
  Stockfish's best move minus win% after the played move, both from the
  mover's view (0 if the played move is Stockfish's choice).
- **classes**: best (= SF move or loss < 1), excellent (< 2.5), good (< 5),
  inaccuracy (>= 5), mistake (>= 10), blunder (>= 15) win% points
  (lichess' 0.1/0.2/0.3 winning-chance thresholds; see --thresholds).
- **accuracy**: per move 103.1668*exp(-0.04354*loss) - 3.1669 + 1, clamped
  0..100 (lichess), averaged over moves. **ACPL**: mean centipawn loss with
  cp clamped to +-1000.
- **phase**: endgame = <= 12 men, or no queens and <= 14 men (kings and
  pawns count); opening = the first 20 plies after the book; else
  middlegame. **NNUE bucket** = (men - 2) // 4, Zimua's output bucket.
- **tactical vs positional**: Stockfish's PV after the played move and its
  best line before it are followed (8 plies, extended to 12 while
  captures/checks continue; a PV that Stockfish cut short is continued
  with the PV of its end position). Tactical if the best line ends >= 2
  points (P1 N3 B3 R5 Q9) of material above the played line -- "drops
  material" when the played line also ends >= 2 below the material
  before the move, else "misses material" -- or the move allows a forced
  mate ("allows mate") or gives up a mate Stockfish had ("misses mate").
  Material lost whatever the mover does (trapped piece) does not count.
  Everything else is positional: the evaluation, not material, was
  wrong -- points at the network / training data.
- **horizon** (tactical errors): the Stockfish depth (counted from the
  position before the move) at which the error becomes visible: the
  larger of (a) the depth from which Stockfish's score after the played
  move stays at least half-way down to its final drop (sees the
  refutation) and (b) the depth from which Stockfish's best line before
  the move stays at least half-way up from the played move's value (finds
  the better move; this is what matters for "misses ..."). "within own
  depth": Stockfish needs no more depth than Zimua reported -> Zimua's
  search had the depth but pruned/reduced the critical line or misjudged
  the leaves (search/pruning or quiescence). "beyond horizon": deeper than
  Zimua searched -> more speed/depth would be needed. Depths of different
  engines are only roughly comparable.
- A move that gives checkmate always counts as best (SF after shows "#").
- **match.py book**: match.py records no opening name; the book prefix is
  the longest OPENINGS line that both games of a Round 2k-1/2k pair start
  with (some lines are prefixes of longer ones, so a pair that followed a
  longer line on its own still has those moves counted as book).
- **misjudged**: Zimua's own score for its move, divided by
  `--engine-scale` (default 0.75, Zimua's deliberate scale), exceeds
  Stockfish's score after the move by more than 1.5 pawns (optimism) -- an
  evaluation problem if positional, a search problem if tactical. Raw
  comparison (`--engine-scale 1`) inflates the gaps.
- **short think**: the move used < 1/3 of the player's median think time
  in that game -- errors clustering here point at time management.
"""


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

CSV_FIELDS = ["file", "game", "round", "white", "black", "result", "player",
              "side", "ply", "move_no", "fen", "played_uci", "played_san",
              "sf_best", "sf_best_san", "sf_before", "sf_after",
              "win_before", "win_after", "loss", "cpl", "accuracy", "class",
              "phase", "pieces", "bucket", "in_check", "capture",
              "gives_check", "eng_score", "eng_depth", "eng_time", "gap_cp",
              "short_think", "tactical", "detect_depth", "causes"]


def write_csv(path, scored):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        for m in scored:
            g = m["game"]
            w.writerow([
                g["file"], g["index"], g["round"], g["white"], g["black"],
                g["result"], m["player"], "w" if m["side"] else "b",
                m["ply"], m["move_no"], m["fen"], m["uci"], m["san"],
                m["sf_best"], m["sf_best_san"], _score_str(m["sf_before"]),
                _after_str(m), "%.2f" % m["win_before"],
                "%.2f" % m["win_after"], "%.2f" % m["loss"], m["cpl"],
                "%.1f" % m["accuracy"], m["cls"], m["phase"], m["pieces"],
                m["bucket"], int(m["in_check"]), int(m["capture"]),
                int(m["gives_check"]),
                _score_str(m["eng_score"]) if m["eng_score"] else "",
                m["eng_depth"] or "",
                "" if m["eng_time"] is None else m["eng_time"],
                "" if m["gap"] is None else m["gap"],
                "" if m["short_think"] is None else int(m["short_think"]),
                m["tactical"] or "", m["detect_depth"] or "",
                "; ".join(m["causes"])])


def write_epd(path, worst):
    with open(path, "w") as f:
        for m in worst:
            b = chess.Board(m["fen"])
            g = m["game"]
            ops = {"c0": "played %s loss %.1f%% cpl %d %s"
                         % (m["san"], m["loss"], m["cpl"], m["cls"]),
                   "c1": "; ".join(m["causes"]) or "-",
                   "id": "%s #%d ply %d %s" % (os.path.basename(g["file"]),
                                               g["index"], m["ply"],
                                               m["player"])}
            if m["sf_best"]:
                ops["bm"] = chess.Move.from_uci(m["sf_best"])
            f.write(b.epd(**ops) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _sigterm(signum, frame):
    raise KeyboardInterrupt  # handled like Ctrl+C: keep finished results


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Analyse games with Stockfish: accuracy, error classes "
                    "and causes per player, phase and NNUE bucket.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Definitions" + __doc__.split("Definitions", 1)[1])
    ap.add_argument("inputs", nargs="+", metavar="PGN",
                    help="PGN files, directories (their *.pgn) or globs")
    ap.add_argument("--stockfish", default=None,
                    help="Stockfish binary (default: 'stockfish' on PATH, "
                         "else /usr/games/stockfish)")
    lim = ap.add_mutually_exclusive_group()
    lim.add_argument("--depth", type=int, default=None,
                     help="search depth per position (default 14)")
    lim.add_argument("--nodes", type=int, default=None,
                     help="search nodes per position instead of depth")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="parallel single-threaded Stockfish processes "
                         "(default: cpu count)")
    ap.add_argument("--hash", type=int, default=16,
                    help="Stockfish Hash MB per worker (default 16)")
    ap.add_argument("--players", default="Zimua",
                    help="regex for the players to analyse (default: names "
                         "containing 'Zimua', case-insensitive)")
    ap.add_argument("--skip-plies", type=int, default=None,
                    help="treat the first N plies of every game as book "
                         "(default: auto -- 'book' comment, else match.py "
                         "OPENINGS prefix for comment-less games)")
    ap.add_argument("--thresholds", default="5,10,15",
                    help="inaccuracy,mistake,blunder win%% loss thresholds "
                         "(default 5,10,15)")
    ap.add_argument("--report", default=None, help="write markdown report")
    ap.add_argument("--csv", default=None, help="write one row per move")
    ap.add_argument("--epd", default=None, help="write worst positions")
    ap.add_argument("--engine-scale", type=float, default=0.75,
                    help="the analysed engines' centipawn scale relative to "
                         "Stockfish's: their own scores are divided by it "
                         "before the optimism/misjudged comparison "
                         "(default 0.75: Zimua's nets are trained with "
                         "--cp-scale 0.75 and its hand-crafted eval is on a "
                         "similar scale; 1 = compare raw)")
    ap.add_argument("--top", type=int, default=50,
                    help="number of worst moves listed (default 50)")
    ap.add_argument("--cache", default=None,
                    help="SQLite cache (default: analysis-cache.sqlite next "
                         "to the first input)")
    args = ap.parse_args(argv)
    if hasattr(signal, "SIGTERM") and \
            threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _sigterm)

    if args.depth is None and args.nodes is None:
        args.depth = 14
    if not args.engine_scale > 0:
        ap.error("--engine-scale must be positive")
    try:
        thresholds = tuple(float(x) for x in args.thresholds.split(","))
        assert len(thresholds) == 3 and thresholds[0] <= thresholds[1] \
            <= thresholds[2]
    except Exception:
        ap.error("--thresholds needs three increasing numbers, e.g. 5,10,15")
    try:
        players_re = re.compile(args.players, re.I)
    except re.error as exc:
        ap.error("bad --players regex: %s" % exc)
    sf_path = args.stockfish or shutil.which("stockfish") or \
        "/usr/games/stockfish"
    if not (os.path.exists(sf_path) or shutil.which(sf_path)):
        ap.error("Stockfish not found at %s (use --stockfish PATH)" % sf_path)

    files = expand_inputs(args.inputs)
    if not files:
        ap.error("no PGN files found")
    games, moves = load_games(files, players_re, args.skip_plies)
    print("%d files, %d games, %d moves to analyse for players /%s/"
          % (len(files), len(games), len(moves), args.players),
          file=sys.stderr)
    if not moves:
        sys.exit("nothing to analyse (check --players; names seen: %s)"
                 % ", ".join(sorted({g["white"] for g in games}
                                    | {g["black"] for g in games})[:20]))

    # Start Stockfish once before creating the cache, so a wrong
    # --stockfish gives a clear error and leaves no empty cache file.
    try:
        probe = open_engine(sf_path, args.hash)
        sf_id = probe.id.get("name", os.path.basename(sf_path))
        probe.quit()
    except (chess.engine.EngineError, chess.engine.EngineTerminatedError,
            OSError, TimeoutError, asyncio.TimeoutError) as exc:
        ap.error("cannot start %s as a UCI engine: %s"
                 % (sf_path, exc or type(exc).__name__))

    if args.cache is None:
        first = files[0]
        args.cache = os.path.join(os.path.dirname(os.path.abspath(first)),
                                  "analysis-cache.sqlite")
    cache = Cache(args.cache)
    limit = chess.engine.Limit(depth=args.depth) if args.nodes is None \
        else chess.engine.Limit(nodes=args.nodes)
    lim_key = "depth=%d" % args.depth if args.nodes is None \
        else "nodes=%d" % args.nodes

    fens = {}
    for m in moves:
        fens.setdefault(m["key_before"], m["fen"])
        if m["terminal_after"] is None:
            fens.setdefault(m["key_after"], m["fen_after"])
    evals = cache.get_many(fens.keys(), lim_key, sf_id)
    todo = {k: f for k, f in fens.items() if k not in evals}
    print("%d unique positions: %d cached, %d to analyse with %s (%s, %d "
          "workers); cache %s"
          % (len(fens), len(evals), len(todo), sf_id, lim_key, args.workers,
             args.cache), file=sys.stderr, flush=True)
    done, secs, interrupted = run_analysis(
        todo, sf_path, limit, lim_key, sf_id, args.workers, args.hash,
        cache, evals)
    # Short Stockfish PVs can stop mid-combination: analyse the end
    # positions of the error lines too (a few rounds), so tactical vs
    # positional is judged on a full window.
    for _ in range(3):
        if interrupted:
            break
        missing = {}
        evaluate_moves(moves, evals, thresholds, missing, args.engine_scale)
        missing = {k: f for k, f in missing.items() if k not in evals}
        evals.update(cache.get_many(missing.keys(), lim_key, sf_id))
        missing = {k: f for k, f in missing.items() if k not in evals}
        if not missing:
            break
        print("extending short PVs of mistakes/blunders: %d positions"
              % len(missing), file=sys.stderr, flush=True)
        d2, s2, interrupted = run_analysis(
            missing, sf_path, limit, lim_key, sf_id, args.workers,
            args.hash, cache, evals)
        done, secs = done + d2, secs + s2
    cache.close()

    print("scoring %d moves" % len(moves), file=sys.stderr, flush=True)
    scored = evaluate_moves(moves, evals, thresholds,
                            engine_scale=args.engine_scale)
    stats = {"sf_id": sf_id, "lim_key": lim_key, "analysed": done,
             "secs": secs, "cached": len(fens) - len(todo),
             "interrupted": interrupted,
             "unanalysed": sum(1 for k in fens if k not in evals),
             "unscored": len(moves) - len(scored)}
    report, worst, by_player, games_of = build_report(games, scored, args,
                                                      stats)
    # concise stdout
    print("\n%-22s %5s %6s %6s %5s %6s %8s %8s %8s"
          % ("player", "games", "moves", "acc", "ACPL", "best%",
             "inacc/100", "mist/100", "blun/100"))
    for p in sorted(by_player):
        s = summarize(by_player[p])
        print("%-22s %5d %6d %6.1f %5.0f %6.1f %8.2f %8.2f %8.2f"
              % (p[:22], games_of[p], s["moves"], s["accuracy"], s["acpl"],
                 s["best"], s["inacc100"], s["mist100"], s["blund100"]))
    if done:
        print("\n%d positions analysed in %s (%.1f pos/s); %d moves scored%s"
              % (done, _fmt_secs(secs), done / max(secs, 1e-9), len(scored),
                 " -- INTERRUPTED, partial" if interrupted else ""))
    else:
        print("\nall %d positions from cache; %d moves scored"
              % (len(fens), len(scored)))
    if args.report:
        with open(args.report, "w") as f:
            f.write(report + "\n")
        print("report: %s" % args.report)
    else:
        errs = [m for m in scored if m["cls"] in ("mistake", "blunder")]
        cc = Counter("tactical" if m["tactical"] else "positional"
                     for m in errs)
        if errs:
            print("errors: %d mistakes/blunders, %d tactical, %d positional "
                  "(use --report for the full breakdown)"
                  % (len(errs), cc["tactical"], cc["positional"]))
    if args.csv:
        write_csv(args.csv, scored)
        print("csv: %s (%d rows)" % (args.csv, len(scored)))
    if args.epd:
        write_epd(args.epd, worst)
        print("epd: %s (%d positions)" % (args.epd, len(worst)))
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
