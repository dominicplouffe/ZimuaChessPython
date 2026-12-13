#!/usr/bin/env python3
"""Test Zimua on Lichess puzzles.

Lichess publishes its whole puzzle database (several million puzzles, with
ratings and themes) at https://database.lichess.org/#puzzles as
lichess_db_puzzle.csv.zst. This script samples puzzles across rating bands,
lets the engine solve them at a fixed time per move, and reports:

  * the success rate per rating band and per theme,
  * an estimated puzzle rating (the rating at which the engine solves half
    of the puzzles: a maximum-likelihood fit of the usual Elo curve),
  * the failed puzzles (CSV, same format) for re-testing later.

Usage:
    .venv/bin/python puzzles.py lichess_db_puzzle.csv.zst --sample 2000
    .venv/bin/python puzzles.py puzzles.csv --themes mateIn2,fork --movetime 500
    .venv/bin/python puzzles.py failed.csv --all          # re-test a file
    .venv/bin/python puzzles.py puzzles.csv --web --results data/run.json
                         # live viewer at http://127.0.0.1:8090, then browse
    .venv/bin/python puzzles.py --view data/run.json      # browse a past run

A puzzle row: PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,
Themes,GameUrl,OpeningTags. FEN is the position BEFORE the opponent's move;
Moves starts with that opponent move, then alternates engine / opponent.
A puzzle is solved when the engine plays every one of its moves; as on
Lichess, any move that delivers checkmate also counts.

Needs python-chess (.venv). Reading .zst needs Python 3.14+
(compression.zstd) or the 'zstandard' package; otherwise unpack it first
with:  zstd -d lichess_db_puzzle.csv.zst
"""

import argparse
import csv
import io
import math
import os
import random
import shlex
import subprocess
import sys
import threading
import time
import queue
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import chess
except ImportError:
    sys.exit("puzzles.py needs python-chess: .venv/bin/pip install -r "
             "requirements.txt, then run it with .venv/bin/python")

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
          "Popularity", "NbPlays", "Themes", "GameUrl", "OpeningTags"]


# ---------------------------------------------------------------------------
# Reading puzzles

def open_text(path):
    """Open a .csv or .csv.zst file as text."""
    if not path.endswith(".zst"):
        return open(path, newline="", encoding="utf-8")
    raw = None
    try:
        from compression import zstd          # Python 3.14+
        raw = zstd.open(path, "rb")
    except ImportError:
        try:
            import zstandard                  # pip install zstandard
            raw = zstandard.ZstdDecompressor().stream_reader(
                open(path, "rb"))
        except ImportError:
            sys.exit("%s is zstd-compressed and this Python cannot read it "
                     "(needs Python 3.14+ or the 'zstandard' package).\n"
                     "Unpack it first:  zstd -d %s" % (path, path))
    return io.TextIOWrapper(raw, encoding="utf-8", newline="")


def read_puzzles(path, themes=None, min_rating=0, max_rating=10**9,
                 min_plays=0):
    """Yield puzzle dicts that pass the filters."""
    want = set(themes) if themes else None
    with open_text(path) as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return
        if first and first[0] != "PuzzleId":   # file without a header row
            reader = _chain([first], reader)
        for row in reader:
            if len(row) < 8:
                continue
            p = dict(zip(FIELDS, row))
            try:
                p["Rating"] = int(p["Rating"])
                plays = int(p.get("NbPlays") or 0)
            except ValueError:
                continue
            if not (min_rating <= p["Rating"] <= max_rating):
                continue
            if plays < min_plays:
                continue
            p["ThemeList"] = p["Themes"].split()
            if want and not want.intersection(p["ThemeList"]):
                continue
            yield p


def _chain(first_rows, rest):
    for r in first_rows:
        yield r
    for r in rest:
        yield r


def sample_puzzles(puzzles, n, band=200, seed=1):
    """Up to about n puzzles spread evenly over rating bands (reservoir
    sampling per band, so the whole multi-million-row file is streamed in
    constant memory)."""
    rng = random.Random(seed)
    bands = {}
    seen = {}
    for p in puzzles:
        b = p["Rating"] // band
        bands.setdefault(b, [])
        seen[b] = seen.get(b, 0) + 1
        res = bands[b]
        cap = max(1, n)  # trimmed to per-band quotas below
        if len(res) < cap:
            res.append(p)
        else:
            j = rng.randrange(seen[b])
            if j < cap:
                res[j] = p
    if not bands:
        return []
    per = max(1, n // len(bands))
    out = []
    for b in sorted(bands):
        rng.shuffle(bands[b])
        out.extend(bands[b][:per])
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Engine

class Engine:
    def __init__(self, cmd, options, limit):
        self.cmd = cmd
        self.options = options
        self.limit = limit          # ("movetime", ms) / ("depth", d) / ("nodes", n)
        self.proc = None
        self.name = cmd

    def start(self):
        self.proc = subprocess.Popen(
            shlex.split(self.cmd), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            bufsize=1, cwd=HERE)
        self.send("uci")
        advertised = {}
        for line in self.read_until("uciok"):
            if line.startswith("id name "):
                self.name = line[8:].strip()
            elif line.startswith("option name "):
                opt = line[len("option name "):].split(" type ")[0].strip()
                advertised[opt.lower()] = opt
        for key, value in self.options:
            real = advertised.get(key.lower())
            if real is None:
                raise RuntimeError("engine has no UCI option %r" % key)
            self.send("setoption name %s value %s" % (real, value))
        self.send("isready")
        self.read_until("readyok")
        # Identical warm-up so the JIT has compiled the search before the
        # first timed puzzle (see match.py WARMUP_FENS).
        try:
            from match import WARMUP_FENS, WARMUP_NODES
        except Exception:
            WARMUP_FENS, WARMUP_NODES = [], 0
        for fen in WARMUP_FENS:
            self.send("position fen " + fen)
            self.send("go nodes %d" % WARMUP_NODES)
            self.read_until("bestmove", timeout=120)

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def read_until(self, token, timeout=60, on_line=None):
        lines = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("engine closed its output")
            line = line.strip()
            lines.append(line)
            if on_line is not None:
                on_line(line)
            if line.startswith(token):
                return lines
        raise RuntimeError("timeout waiting for " + token)

    def bestmove(self, fen, moves, on_info=None):
        """Returns (move, info) where info is the last search report:
        {depth, score_cp | score_mate, nodes, time, pv: [uci, ...]}."""
        pos = "position fen " + fen
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        kind, value = self.limit
        self.send("go %s %d" % (kind, value))
        timeout = (value / 1000.0 + 30) if kind == "movetime" else 600
        info = {}

        def on_line(line):
            if line.startswith("info ") and " pv " in line:
                parsed = parse_info(line)
                if parsed:
                    info.clear()
                    info.update(parsed)
                    if on_info is not None:
                        on_info(dict(parsed))
        lines = self.read_until("bestmove", timeout=timeout, on_line=on_line)
        return lines[-1].split()[1], dict(info)

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok")

    def quit(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def parse_info(line):
    t = line.split()
    out = {}
    try:
        for key in ("depth", "nodes", "time"):
            if key in t:
                out[key] = int(t[t.index(key) + 1])
        if "score" in t:
            i = t.index("score")
            if t[i + 1] == "cp":
                out["score_cp"] = int(t[i + 2])
            elif t[i + 1] == "mate":
                out["score_mate"] = int(t[i + 2])
        if "pv" in t:
            out["pv"] = t[t.index("pv") + 1:][:12]
    except (ValueError, IndexError):
        return None
    return out


def pv_san(board, pv):
    """UCI line -> SAN list from `board` (stops at the first illegal move)."""
    b = board.copy(stack=False)
    out = []
    for u in pv or []:
        try:
            m = chess.Move.from_uci(u)
        except ValueError:
            break
        if m not in b.legal_moves:
            break
        out.append(b.san(m))
        b.push(m)
    return out


# ---------------------------------------------------------------------------
# Solving

def solve(engine, puzzle, steps=None, live=None):
    """Play the puzzle. Returns (solved, ply_of_failure, engine_move,
    expected_move). If `steps` is a list, one dict per engine move is
    appended: fen, expected, played, search info and its line in SAN.
    `live(fen, lastmove, info)` is called as the engine thinks."""
    board = chess.Board(puzzle["FEN"])
    moves = puzzle["Moves"].split()
    played = []
    engine.new_game()
    for i, mv in enumerate(moves):
        if i % 2 == 0:              # opponent's move (the first is the setup)
            board.push_uci(mv)
            played.append(mv)
            continue
        fen = board.fen()
        on_info = None
        if live is not None:
            live(fen, played[-1], {})
            on_info = lambda inf, _f=fen, _l=played[-1]: live(_f, _l, inf)
        got, info = engine.bestmove(puzzle["FEN"], played, on_info)
        if steps is not None:
            step = {"fen": fen, "expected": mv, "played": got,
                    "expected_san": pv_san(board, [mv])[:1],
                    "played_san": pv_san(board, [got])[:1],
                    "pv": info.get("pv", []),
                    "pv_san": pv_san(board, info.get("pv", [])),
                    "depth": info.get("depth"), "nodes": info.get("nodes"),
                    "time": info.get("time"),
                    "score_cp": info.get("score_cp"),
                    "score_mate": info.get("score_mate")}
            steps.append(step)
        try:
            gmove = chess.Move.from_uci(got)
        except ValueError:
            return False, i, got, mv
        if gmove not in board.legal_moves:
            return False, i, got, mv
        if got != mv:
            board.push(gmove)
            if board.is_checkmate():  # any mate is accepted, as on Lichess
                if steps is not None:
                    steps[-1]["alt_mate"] = True
                return True, None, got, mv
            return False, i, got, mv
        board.push(gmove)
        played.append(mv)
    return True, None, None, None


class Live:
    """What the viewer shows: per-worker boards and finished results."""

    def __init__(self, puzzles, args):
        self.lock = threading.Lock()
        self.puzzles = puzzles
        self.args = args
        self.workers = {}
        self.records = [None] * len(puzzles)
        self.running = True
        self.engine = None
        self.limit = None
        self.started = time.time()

    def worker(self, wid, **state):
        with self.lock:
            self.workers.setdefault(wid, {}).update(state)

    def finish(self, idx, record):
        with self.lock:
            self.records[idx] = record

    def snapshot(self):
        with self.lock:
            recs = [r for r in self.records if r is not None]
            return {
                "running": self.running, "engine": self.engine,
                "limit": self.limit, "total": len(self.puzzles),
                "done": len(recs),
                "solved": sum(1 for r in recs if r["solved"]),
                "elapsed": round(time.time() - self.started, 1),
                "workers": [dict(v, id=k) for k, v in
                            sorted(self.workers.items())],
                "summary": summarize(recs, self.args.band,
                                     self.args.min_theme)}

    def results(self):
        with self.lock:
            return [summary_row(i, r) for i, r in enumerate(self.records)
                    if r is not None]

    def detail(self, idx):
        with self.lock:
            if 0 <= idx < len(self.records):
                return self.records[idx]
        return None


def make_record(p, res, steps):
    solved, fail_ply, got, exp = res
    return {"id": p["PuzzleId"], "rating": p["Rating"],
            "themes": p["ThemeList"], "fen": p["FEN"],
            "moves": p["Moves"].split(), "solved": bool(solved),
            "fail_ply": fail_ply, "played": got, "expected": exp,
            "url": "https://lichess.org/training/%s" % p["PuzzleId"],
            "game_url": p.get("GameUrl", ""), "steps": steps}


def summary_row(idx, r):
    last = r["steps"][-1] if r["steps"] else {}
    return {"idx": idx, "id": r["id"], "rating": r["rating"],
            "themes": r["themes"], "solved": r["solved"],
            "fail_move": None if r["fail_ply"] is None
            else (r["fail_ply"] + 1) // 2,
            "played_san": (last.get("played_san") or [r["played"]])[0]
            if not r["solved"] else None,
            "expected_san": (last.get("expected_san") or [r["expected"]])[0]
            if not r["solved"] else None,
            "depth": last.get("depth")}


def summarize(recs, band, min_theme):
    bands, themes = {}, {}
    for r in recs:
        b = r["rating"] // band * band
        t = bands.setdefault(b, [0, 0])
        t[0] += 1
        t[1] += r["solved"]
        for th in r["themes"]:
            t = themes.setdefault(th, [0, 0])
            t[0] += 1
            t[1] += r["solved"]
    est, lo, hi = fit_rating([(r["rating"], r["solved"]) for r in recs])
    return {"bands": [[b, n, k] for b, (n, k) in sorted(bands.items())],
            "band": band,
            "themes": sorted([[th, n, k] for th, (n, k) in themes.items()
                              if n >= min_theme],
                             key=lambda x: x[2] / x[1]),
            "rating": None if est is None else [round(est), round(lo),
                                                round(hi)]}


def run_all(puzzles, args, options, live=None):
    limit = (("depth", args.depth) if args.depth else
             ("nodes", args.nodes) if args.nodes else
             ("movetime", args.movetime))
    jobs = queue.Queue()
    for i, p in enumerate(puzzles):
        jobs.put((i, p))
    results = [None] * len(puzzles)
    lock = threading.Lock()
    done = [0]
    name = [None]
    t0 = time.time()
    errors = []

    def worker(wid):
        eng = Engine(args.engine, options, limit)
        try:
            if live is not None:
                live.worker(wid, status="warming up", puzzle=None)
            eng.start()
            name[0] = eng.name
            if live is not None:
                live.engine = eng.name
                live.limit = list(limit)
            while True:
                try:
                    i, p = jobs.get_nowait()
                except queue.Empty:
                    if live is not None:
                        live.worker(wid, status="idle", puzzle=None)
                    return
                steps = [] if live is not None else None
                cb = None
                if live is not None:
                    live.worker(wid, status="solving", idx=i,
                                puzzle={"id": p["PuzzleId"],
                                        "rating": p["Rating"],
                                        "themes": p["ThemeList"]},
                                fen=p["FEN"], lastmove=None, info={})
                    cb = lambda fen, lm, inf, _w=wid: live.worker(
                        _w, fen=fen, lastmove=lm, info=inf)
                try:
                    results[i] = solve(eng, p, steps, cb)
                    if live is not None:
                        live.finish(i, make_record(p, results[i], steps))
                except RuntimeError as exc:
                    # restart a crashed/hung engine and count the puzzle
                    # as failed rather than losing the run
                    results[i] = (False, -1, "error", str(exc))
                    if live is not None:
                        live.finish(i, make_record(p, results[i],
                                                   steps or []))
                    eng.quit()
                    eng = Engine(args.engine, options, limit)
                    eng.start()
                with lock:
                    done[0] += 1
                    n = done[0]
                if n % 50 == 0 or n == len(puzzles):
                    el = time.time() - t0
                    print("  %d/%d puzzles  %.1f/s  ETA %.0fs" % (
                        n, len(puzzles), n / el,
                        (len(puzzles) - n) * el / n), file=sys.stderr,
                        flush=True)
        except Exception as exc:
            errors.append(str(exc))
        finally:
            eng.quit()

    threads = [threading.Thread(target=worker, args=(w,), daemon=True)
               for w in range(max(1, args.workers))]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        print("interrupted: reporting the puzzles finished so far",
              file=sys.stderr)
        while not jobs.empty():
            try:
                jobs.get_nowait()
            except queue.Empty:
                break
        for t in threads:
            t.join(30)
    if errors and not any(results):
        sys.exit("engine failed to start: %s" % errors[0])
    return results, name[0] or args.engine, limit


# ---------------------------------------------------------------------------
# Statistics

def expected(r_engine, r_puzzle):
    return 1.0 / (1.0 + 10 ** ((r_puzzle - r_engine) / 400.0))


def fit_rating(pairs):
    """Maximum-likelihood rating from (puzzle_rating, solved) pairs, with an
    approximate 95% interval from the curvature of the log-likelihood."""
    if not pairs:
        return None, None, None
    solved = sum(1 for _, s in pairs if s)
    if solved == 0 or solved == len(pairs):
        return None, None, None   # no finite estimate
    lo, hi = -1000.0, 5000.0
    for _ in range(100):          # derivative of the log-likelihood
        mid = (lo + hi) / 2
        g = sum((1.0 if s else 0.0) - expected(mid, r) for r, s in pairs)
        if g > 0:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    k = math.log(10) / 400.0
    info = sum(k * k * expected(r, pr) * (1 - expected(r, pr))
               for pr, _ in pairs)
    se = 1.0 / math.sqrt(info) if info > 0 else float("inf")
    return r, r - 1.96 * se, r + 1.96 * se


def report(puzzles, results, engine_name, limit, args):
    rows = [(p, r) for p, r in zip(puzzles, results) if r is not None]
    n = len(rows)
    ok = sum(1 for _, r in rows if r[0])
    L = []
    L.append("# Puzzle results: %s\n" % engine_name)
    L.append("%d puzzles from %s, %s %s per move, %d worker(s)  " % (
        n, os.path.basename(args.file), limit[0], limit[1], args.workers))
    L.append("Solved **%d/%d (%.1f%%)**\n" % (ok, n, 100.0 * ok / max(n, 1)))
    r, lo, hi = fit_rating([(p["Rating"], res[0]) for p, res in rows])
    if r is not None:
        L.append("Estimated puzzle rating: **%.0f** (95%% CI %.0f..%.0f) — "
                 "the Lichess puzzle rating at which this engine, at this "
                 "time per move, solves half the puzzles. Lichess puzzle "
                 "ratings are their own scale (not FIDE, not CCRL).\n"
                 % (r, lo, hi))
    else:
        L.append("Puzzle rating: no finite estimate (all solved or all "
                 "failed) — use a wider rating range.\n")

    L.append("## By rating band\n")
    L.append("| rating | puzzles | solved | rate |")
    L.append("|---|---|---|---|")
    bands = {}
    for p, res in rows:
        b = p["Rating"] // args.band * args.band
        t = bands.setdefault(b, [0, 0])
        t[0] += 1
        t[1] += 1 if res[0] else 0
    for b in sorted(bands):
        t = bands[b]
        L.append("| %d-%d | %d | %d | %.0f%% |" % (
            b, b + args.band - 1, t[0], t[1], 100.0 * t[1] / t[0]))

    L.append("\n## By theme (themes with >= %d puzzles, weakest first)\n"
             % args.min_theme)
    L.append("| theme | puzzles | solved | rate | avg rating |")
    L.append("|---|---|---|---|---|")
    themes = {}
    for p, res in rows:
        for th in p["ThemeList"]:
            t = themes.setdefault(th, [0, 0, 0])
            t[0] += 1
            t[1] += 1 if res[0] else 0
            t[2] += p["Rating"]
    for th, t in sorted(themes.items(), key=lambda kv: kv[1][1] / kv[1][0]):
        if t[0] >= args.min_theme:
            L.append("| %s | %d | %d | %.0f%% | %.0f |" % (
                th, t[0], t[1], 100.0 * t[1] / t[0], t[2] / t[0]))

    fails = [(p, res) for p, res in rows if not res[0]]
    if fails:
        L.append("\n## Failed puzzles (lowest rated first, up to %d)\n"
                 % args.top)
        L.append("| puzzle | rating | themes | failed at | played | "
                 "expected |")
        L.append("|---|---|---|---|---|---|")
        for p, res in sorted(fails, key=lambda x: x[0]["Rating"])[:args.top]:
            L.append("| [%s](https://lichess.org/training/%s) | %d | %s | "
                     "move %s | %s | %s |" % (
                         p["PuzzleId"], p["PuzzleId"], p["Rating"],
                         " ".join(p["ThemeList"][:4]),
                         "-" if res[1] is None else (res[1] + 1) // 2,
                         res[2], res[3]))
    return "\n".join(L) + "\n", ok, n


# ---------------------------------------------------------------------------
# Web viewer (web/puzzles.html)

def make_handler(live):
    page = os.path.join(HERE, "web", "puzzles.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, cache=False):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control",
                             "public, max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(json.dumps(obj), "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(page, "rb") as f:
                    return self._send(f.read(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(live.snapshot())
            if path == "/api/results":
                return self._json(live.results())
            m = re.match(r"^/api/puzzle/(\d+)$", path)
            if m:
                rec = live.detail(int(m.group(1)))
                if rec is not None:
                    return self._json(rec)
            m = re.match(r"^/piece/([wb][PNBRQK])\.svg$", path)
            if m:
                from tournament import piece_svg
                return self._send(piece_svg(m.group(1)), "image/svg+xml",
                                  cache=True)
            self.send_response(404)
            self.end_headers()
    return Handler


def serve(live, host, port):
    server = ThreadingHTTPServer((host, port), make_handler(live))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("viewer at  http://%s:%d" % (host, port), file=sys.stderr,
          flush=True)
    return server


def save_results(path, live):
    data = {"engine": live.engine, "limit": live.limit,
            "band": live.args.band, "min_theme": live.args.min_theme,
            "records": [r for r in live.records if r is not None]}
    with open(path, "w") as f:
        json.dump(data, f)


def load_results(path, args):
    with open(path) as f:
        data = json.load(f)
    recs = data.get("records", [])
    args.band = data.get("band", args.band)
    args.min_theme = data.get("min_theme", args.min_theme)
    live = Live([None] * len(recs), args)
    live.records = recs
    live.running = False
    live.engine = data.get("engine")
    live.limit = data.get("limit")
    return live


def wait_forever(msg):
    print(msg, file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("file", nargs="?", help="lichess_db_puzzle.csv(.zst) "
                    "or a CSV of puzzles in the same format")
    ap.add_argument("--engine", default="./ziuma.sh",
                    help="engine command (default ./ziuma.sh: main.py "
                         "under PyPy); e.g. ./versions/zimua-1.11.sh")
    ap.add_argument("--option", action="append", default=[],
                    metavar="NAME=VALUE", help="UCI option (repeatable)")
    lim = ap.add_mutually_exclusive_group()
    lim.add_argument("--movetime", type=int, default=1000,
                     help="ms per engine move (default 1000)")
    lim.add_argument("--depth", type=int, default=None)
    lim.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--sample", type=int, default=1000,
                    help="number of puzzles, spread evenly over rating "
                         "bands (default 1000)")
    ap.add_argument("--all", action="store_true",
                    help="use every puzzle in the file (e.g. a failed.csv)")
    ap.add_argument("--band", type=int, default=200,
                    help="rating band width for sampling/report (200)")
    ap.add_argument("--min-rating", type=int, default=0)
    ap.add_argument("--max-rating", type=int, default=10**9)
    ap.add_argument("--min-plays", type=int, default=100,
                    help="skip puzzles played fewer times (unreliable "
                         "ratings; default 100)")
    ap.add_argument("--themes", default=None,
                    help="comma-separated themes, e.g. mateIn2,fork")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel engine processes (default: cores - 1)")
    ap.add_argument("--report", default=None, help="write markdown report")
    ap.add_argument("--failed", default=None,
                    help="write the failed puzzles as CSV (re-test later "
                         "with --all)")
    ap.add_argument("--web", action="store_true",
                    help="live viewer in the browser while solving (then "
                         "keeps serving the results until Ctrl+C)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="viewer address (default localhost only; e.g. "
                         "your LAN IP or 0.0.0.0 — no authentication)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--results", default=None,
                    help="save every puzzle's moves and search info as "
                         "JSON (browse later with --view)")
    ap.add_argument("--view", default=None, metavar="RESULTS.json",
                    help="only browse a saved --results file")
    ap.add_argument("--min-theme", type=int, default=10,
                    help="list themes with at least this many puzzles")
    ap.add_argument("--top", type=int, default=30,
                    help="failed puzzles listed in the report")
    args = ap.parse_args(argv)
    if args.view:
        live = load_results(args.view, args)
        serve(live, args.host, args.port)
        wait_forever("browsing %d puzzles from %s (Ctrl+C to quit)"
                     % (len(live.records), args.view))
        return
    if not args.file:
        ap.error("give a puzzle file (or --view RESULTS.json)")

    options = []
    for o in args.option:
        if "=" not in o:
            ap.error("--option needs NAME=VALUE")
        k, v = o.split("=", 1)
        options.append((k.strip(), os.path.expanduser(v.strip())))
    themes = [t for t in (args.themes or "").split(",") if t]

    stream = read_puzzles(args.file, themes, args.min_rating,
                          args.max_rating, 0 if args.all else args.min_plays)
    if args.all:
        puzzles = list(stream)
    else:
        print("sampling %d puzzles from %s ..." % (args.sample, args.file),
              file=sys.stderr, flush=True)
        puzzles = sample_puzzles(stream, args.sample, args.band, args.seed)
    if not puzzles:
        sys.exit("no puzzles matched")
    print("solving %d puzzles with %d worker(s) ..." % (
        len(puzzles), args.workers), file=sys.stderr, flush=True)

    live = None
    if args.web or args.results:
        live = Live(puzzles, args)
    if args.web:
        serve(live, args.host, args.port)
    results, name, limit = run_all(puzzles, args, options, live)
    if live is not None:
        live.running = False
        live.engine = name
        live.limit = list(limit)
    text, ok, n = report(puzzles, results, name, limit, args)
    print(text.split("\n## By rating band")[0])
    if args.report:
        with open(args.report, "w") as f:
            f.write(text)
        print("report: %s" % args.report)
    if args.failed:
        with open(args.failed, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            for p, res in zip(puzzles, results):
                if res is not None and not res[0]:
                    w.writerow([p.get(k, "") if k != "Rating" else p["Rating"]
                                for k in FIELDS])
        print("failed puzzles: %s" % args.failed)
    if args.results and live is not None:
        save_results(args.results, live)
        print("results: %s (browse with: puzzles.py --view %s)"
              % (args.results, args.results))
    if args.web:
        wait_forever("done; the viewer keeps serving the results "
                     "(Ctrl+C to quit)")


if __name__ == "__main__":
    main()
