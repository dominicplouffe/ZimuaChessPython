#!/usr/bin/env python3
"""Disagreement set: positions from Zimua's lost and drawn games where
Zimua and Stockfish disagree, kept as a fixed test set to measure eval
and search changes in minutes instead of a multi-hour match.

    # 1. Build the set from games (tournament / match / GUI PGNs)
    .venv/bin/python disagree.py build tournaments/night1/all.pgn \\
        --stockfish /usr/bin/stockfish --out sets/night1.jsonl

    # 2. Measure an engine (version file and/or net) on the held-out half
    .venv/bin/python disagree.py score sets/night1.jsonl
    .venv/bin/python disagree.py score sets/night1.jsonl \\
        --engine versions/zimua-1.11.py --evalfile none   # HCE

How a position gets in (`build`). For every position of a selected
player's game that the player lost or drew (--results), with that player
to move and after the opening book:

  * Stockfish searches it (--depth, cached in the same SQLite cache as
    analyze_games.py, so the two tools share work);
  * the Zimua under test (--engine, default main.py) gives its static
    eval and a fixed-node search (--nodes: deterministic, unlike time);
  * eval gap  = win%(Zimua search score) - win%(Stockfish score), mover's
    point of view, Zimua's score first divided by --engine-scale (0.75,
    see analyze_games.engine_cp). > 0 means Zimua is too optimistic;
  * move loss = win%(Stockfish best) - win%(after Zimua's chosen move),
    the latter from a second Stockfish search; 0 when the moves match.

A position is *flagged* when |eval gap| >= --threshold or move loss >=
--threshold (win% points, default 10 = lichess' "mistake"). Its kind is
"eval" (score wrong), "search" (score fine, move wrong) or "both".
Positions where Stockfish gives the mover < --lost win% are skipped: once
the game is gone nothing there matters.

A misjudgement usually persists for many moves. Consecutive flagged
positions of one side (gaps of up to --run-gap plies) form a *run*, and
only its first position, the onset, is kept, with the run's length and
worst gap; at most --max-per-game runs per game (largest first). The
onset is where the engine first went wrong, which is what a fix must
change; the later positions mostly repeat it.

Every record has a "split" (test / train), decided per *game* from a hash
of its moves, so positions of one game never land on both sides. Measure
on "test" and only ever use "train" for training data or tuning, or the
numbers stop meaning anything.

Auto tags: the phase (opening / middlegame / endgame, as in
analyze_games.py), "closed" (>= 3 pawns blocked head-on by an enemy pawn)
and "quiet" (not in check and Stockfish's move is not a capture or a
promotion). Add your own in the "tags" list of a record (e.g. "outpost",
"bad-bishop"); `score` breaks results down by every tag it finds.

Output: one JSON object per line (see make_record for the fields), plus a
summary on stdout, including how often closed and open positions get
flagged, which tests "Zimua struggles in closed positions" directly.

Needs python-chess (requirements.txt) and a Stockfish binary. Zimua runs
in-process, under whatever interpreter runs this script: run it with
PyPy (with python-chess installed for it) for ~3x faster Zimua searches.
"""

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import shutil
import signal
import sys
import time
from collections import Counter, defaultdict

try:
    import chess
    import chess.engine
except ImportError:
    sys.exit("disagree.py needs python-chess:\n"
             "  .venv/bin/pip install -r requirements.txt")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_games as ag  # noqa: E402  (reused helpers and cache)

DEFAULT_THRESHOLD = 10.0      # win% points (lichess "mistake")
DEFAULT_LOST = 10.0           # skip positions the mover has < this win%
DEFAULT_NODES = 40000
DEFAULT_DEPTH = 18
CLOSED_BLOCKED = 3            # blocked pawn pairs for the "closed" tag

# ---------------------------------------------------------------------------
# Pure helpers (tested in tests_disagree.py)
# ---------------------------------------------------------------------------


def blocked_pawns(board):
    """Number of white pawns with a black pawn directly in front of them,
    i.e. pawn pairs locked head-on."""
    wp = board.pieces_mask(chess.PAWN, chess.WHITE)
    bp = board.pieces_mask(chess.PAWN, chess.BLACK)
    return chess.popcount((wp << 8) & bp & chess.BB_ALL)


def position_tags(board, sf_best_uci, phase):
    tags = [phase]
    if blocked_pawns(board) >= CLOSED_BLOCKED:
        tags.append("closed")
    if not board.is_check():
        mv = chess.Move.from_uci(sf_best_uci) if sf_best_uci else None
        if mv is None or not (board.is_capture(mv) or mv.promotion):
            tags.append("quiet")
    return tags


def result_for(result, side):
    """'win' / 'draw' / 'loss' for `side` (chess.WHITE/BLACK) from a PGN
    result string, or None when unfinished."""
    if result == "1/2-1/2":
        return "draw"
    if result == "1-0":
        return "win" if side == chess.WHITE else "loss"
    if result == "0-1":
        return "win" if side == chess.BLACK else "loss"
    return None


def game_split(moves_uci, test_fraction):
    """'test' or 'train', from a hash of the game's moves (stable across
    runs and machines; both colours of a game share it)."""
    h = hashlib.sha1(" ".join(moves_uci).encode()).hexdigest()
    return "test" if int(h[:8], 16) / 16.0 ** 8 < test_fraction else "train"


def zimua_score(score, mate_value, mate_bound):
    """Zimua's integer search score -> (cp, mate) as analyze_games uses
    them. Mate distances are approximate (only the sign matters to
    win_pct)."""
    if score >= mate_bound:
        return (None, max(1, (mate_value - score + 1) // 2))
    if score <= -mate_bound:
        return (None, -max(1, (mate_value + score + 1) // 2))
    return (score, None)


def win(score, scale=1.0):
    """win% of a (cp, mate) score, Zimua scores rescaled by `scale`."""
    cp = ag.engine_cp(score, scale)
    mate = score[1]
    return ag.win_pct(None, mate) if mate is not None else ag.win_pct(cp)


def find_runs(flagged, run_gap):
    """Group flagged positions (dicts with "ply" and "side") into runs:
    same side, consecutive flagged plies at most run_gap apart. Returns a
    list of runs, each a list in ply order."""
    runs = []
    last = {}
    for p in sorted(flagged, key=lambda p: p["ply"]):
        run = last.get(p["side"])
        if run is not None and p["ply"] - run[-1]["ply"] <= run_gap:
            run.append(p)
        else:
            run = [p]
            runs.append(run)
            last[p["side"]] = run
    return runs


def severity(p):
    return max(abs(p["gap"]), p["move_loss"] or 0.0)


def kind_of(gap, move_loss, threshold):
    e = abs(gap) >= threshold
    s = (move_loss or 0.0) >= threshold
    if e and s:
        return "both"
    if e:
        return "eval"
    if s:
        return "search"
    return None


def pick_onsets(runs, max_per_game):
    """The onset of each run, with run stats; the max_per_game runs with
    the worst gap, returned in ply order."""
    out = []
    for run in runs:
        onset = dict(run[0])
        onset["run_len"] = len(run)
        onset["run_max"] = round(max(severity(p) for p in run), 1)
        out.append(onset)
    out.sort(key=lambda p: -p["run_max"])
    out = out[:max_per_game] if max_per_game > 0 else out
    return sorted(out, key=lambda p: p["ply"])


# ---------------------------------------------------------------------------
# Zimua (in-process) and Stockfish, per worker process
# ---------------------------------------------------------------------------

_W = {}   # worker state: engine module, Stockfish, limits


def load_zimua(path, evalfile):
    """Import an engine file (main.py or versions/zimua-X.py) as a module
    and activate the requested net: None = its default, "none" = HCE."""
    spec = importlib.util.spec_from_file_location(
        "zimua_under_test", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if evalfile is not None:
        if evalfile.lower() in ("", "none", "hce"):
            mod.set_network(None)
        else:
            p = mod.resolve_evalfile(evalfile) if hasattr(
                mod, "resolve_evalfile") else evalfile
            if p is None or not os.path.exists(p):
                raise SystemExit("evalfile %s not found" % evalfile)
            mod.set_network(mod.load_network(p))
    return mod


def zimua_eval(mod, fen, nodes):
    """(static, (cp, mate) search score, best uci) from the mover's side.
    static is None in check (a static eval is meaningless there)."""
    pos = mod.Position(fen)
    static = None if pos.in_check() else pos.evaluate()
    s = mod.Searcher()
    move, score = s.search(pos, node_limit=nodes, info=False)
    best = mod.move_to_uci(move) if move else None
    return static, zimua_score(score, mod.MATE, mod.MATE_BOUND), best


def _init_worker(engine_path, evalfile, sf_path, depth, nodes, hash_mb):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent handles ^C
    _W["mod"] = load_zimua(engine_path, evalfile)
    _W["nodes"] = nodes
    _W["sf"] = ag.open_engine(sf_path, hash_mb) if sf_path else None
    _W["limit"] = chess.engine.Limit(depth=depth)


def _sf(fen):
    return ag.analyse_fen(_W["sf"], fen, _W["limit"])


def _work(task):
    """One position: Zimua static + search, Stockfish before (unless
    cached) and after Zimua's move when it differs from Stockfish's."""
    fen, sf_before, after_cache = task
    static, zscore, zbest = zimua_eval(_W["mod"], fen, _W["nodes"])
    new = {}
    if sf_before is None:
        if _W["sf"] is None:
            return {"fen": fen, "error": "no Stockfish result"}
        sf_before = _sf(fen)
        new[ag.pos_key(chess.Board(fen))] = sf_before
    sf_after = None
    if zbest and sf_before["best"] and zbest != sf_before["best"]:
        b = chess.Board(fen)
        b.push(chess.Move.from_uci(zbest))
        key = ag.pos_key(b)
        sf_after = after_cache.get(key) if after_cache else None
        if sf_after is None and b.outcome(claim_draw=False) is None \
                and _W["sf"] is not None:
            sf_after = _sf(b.fen())
            new[key] = sf_after
        elif sf_after is None:
            term = ag._terminal_score(b)
            sf_after = {"cp": 0, "mate": None} if term == (0, None) else \
                {"cp": None, "mate": 0} if term == ag.MATED else None
    return {"fen": fen, "static": static, "zscore": zscore, "zbest": zbest,
            "sf": sf_before, "sf_after": sf_after, "new": new}


def measure(r, scale):
    """Eval gap / static gap / move loss for one worker result."""
    sf = (r["sf"]["cp"], r["sf"]["mate"])
    w_sf = win(sf)
    gap = win(r["zscore"], scale) - w_sf
    sgap = None if r["static"] is None else \
        win((r["static"], None), scale) - w_sf
    if r["zbest"] == r["sf"]["best"]:
        loss = 0.0
    elif r["sf_after"] is None:
        loss = None   # unknown (no Stockfish for the after-position)
    else:
        a = r["sf_after"]
        loss = max(0.0, w_sf - win(ag.neg((a["cp"], a["mate"]))))
    return gap, sgap, loss


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------


def find_stockfish(path):
    path = path or shutil.which("stockfish") or "/usr/games/stockfish"
    if not os.path.exists(path):
        sys.exit("Stockfish not found; pass --stockfish PATH")
    return path


def sf_identity(sf_path):
    eng = chess.engine.SimpleEngine.popen_uci([sf_path])
    try:
        return eng.id.get("name", os.path.basename(sf_path))
    finally:
        eng.quit()


def run_pool(tasks, args, sf_path, label):
    """Run _work over tasks with a worker pool; yields results as they
    finish (order not kept). Ctrl+C stops cleanly with what is done."""
    if not tasks:
        return
    workers = max(1, min(args.workers, len(tasks)))
    ctx = mp.get_context("spawn")   # fresh module state per worker
    pool = ctx.Pool(workers, _init_worker,
                    (args.engine, args.evalfile, sf_path, args.depth,
                     args.nodes, args.hash))
    t0 = time.time()
    try:
        for i, r in enumerate(pool.imap_unordered(_work, tasks), 1):
            yield r
            if i % 25 == 0 or i == len(tasks):
                el = time.time() - t0
                print("  %s: %d/%d positions (%.1f/s)" % (
                    label, i, len(tasks), i / max(el, 1e-6)),
                    file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        print("interrupted: keeping what is finished", file=sys.stderr)
        raise
    finally:
        # terminate, not close: each worker's python-chess engine thread is
        # not a daemon, so a worker never exits by itself and close() +
        # join() would wait forever. Stockfish (own process group) quits
        # when its stdin closes with the worker.
        pool.terminate()
        pool.join()


def add_common(ap):
    ap.add_argument("--engine", default=os.path.join(HERE, "main.py"),
                    help="Zimua engine file to test (default main.py; "
                         "e.g. versions/zimua-1.11.py)")
    ap.add_argument("--evalfile", default=None,
                    help="net for the engine (default: its own default; "
                         "'none' = hand-crafted eval)")
    ap.add_argument("--nodes", type=int, default=DEFAULT_NODES,
                    help="Zimua search node limit (default %d)"
                         % DEFAULT_NODES)
    ap.add_argument("--stockfish", default=None, help="Stockfish binary")
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH,
                    help="Stockfish depth (default %d)" % DEFAULT_DEPTH)
    ap.add_argument("--hash", type=int, default=64,
                    help="Stockfish hash per worker, MB (default 64)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--engine-scale", type=float, default=0.75,
                    help="Zimua's cp scale relative to Stockfish's "
                         "(default 0.75, see analyze_games.py)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="win%% points that count as a disagreement "
                         "(default %g)" % DEFAULT_THRESHOLD)
    ap.add_argument("--cache", default=None,
                    help="Stockfish SQLite cache (default "
                         "analysis-cache.sqlite next to the input)")


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def make_record(p, g, args, sf_id, lim_key):
    """The JSON record written for one kept position."""
    return {
        "fen": p["fen"],
        "kind": p["kind"],
        "split": g["split"],
        "tags": p["tags"],
        "gap": round(p["gap"], 1),            # Zimua search vs SF, win%
        "static_gap": None if p["sgap"] is None else round(p["sgap"], 1),
        "move_loss": None if p["move_loss"] is None
        else round(p["move_loss"], 1),
        "run_len": p["run_len"],               # flagged positions in a row
        "run_max": p["run_max"],               # worst gap/loss in that run
        "blocked_pawns": p["blocked"],
        "sf": {"cp": p["sf"]["cp"], "mate": p["sf"]["mate"],
               "best": p["sf"]["best"], "pv": p["sf"]["pv"][:10],
               "depth": p["sf"]["depth"], "engine": sf_id, "limit": lim_key},
        "zimua": {"static": p["static"], "cp": p["zscore"][0],
                  "mate": p["zscore"][1], "best": p["zbest"],
                  "nodes": args.nodes,
                  "engine": os.path.basename(args.engine),
                  "evalfile": args.evalfile},
        "played": p["played"],
        "game": {"file": os.path.basename(g["file"]), "index": g["index"],
                 "white": g["white"], "black": g["black"],
                 "result": g["result"], "move_no": p["move_no"],
                 "ply": p["ply"]},
    }


def cmd_build(args):
    files = ag.expand_inputs(args.inputs)
    if not files:
        sys.exit("no PGN files found")
    want = set(args.results.split(","))
    players = re.compile(args.players)
    games, moves = ag.load_games(files, players, args.skip_plies)

    # Selected-player positions from games that player lost / drew.
    gmeta = {}
    todo = []
    by_game = defaultdict(list)
    for m in moves:
        g = m["game"]
        if result_for(g["result"], m["side"]) not in want:
            continue
        by_game[id(g)].append(m)
        gmeta[id(g)] = g
    for gid, ms in by_game.items():
        g = gmeta[gid]
        g["split"] = game_split([m["uci"] for m in g["moves"]],
                                args.test_fraction)
        todo.extend(ms)
    n_games = len(by_game)
    print("%d games read, %d lost/drawn by %s (%s), %d positions"
          % (len(games), n_games, args.players, args.results, len(todo)))
    if not todo:
        return 1

    sf_path = find_stockfish(args.stockfish)
    sf_id = sf_identity(sf_path)
    lim_key = "depth=%d" % args.depth
    cache = ag.Cache(args.cache or os.path.join(
        os.path.dirname(os.path.abspath(files[0])), "analysis-cache.sqlite"))
    keys = {m["key_before"] for m in todo} | {m["key_after"] for m in todo}
    cached = cache.get_many(keys, lim_key, sf_id)
    fen_to_moves = defaultdict(list)
    for m in todo:
        fen_to_moves[m["fen"]].append(m)
    # The position after the played move is often cached already
    # (analyze_games.py analyses it); it is reused when Zimua still
    # chooses that move.
    tasks = []
    for fen, ms in fen_to_moves.items():
        tasks.append((fen, cached.get(ms[0]["key_before"]),
                      {k: v for k, v in ((ms[0]["key_after"],
                                          cached.get(ms[0]["key_after"])),)
                       if v is not None}))
    print("Stockfish %s %s, Zimua %s (%s) %d nodes, %d workers; "
          "%d unique positions, %d cached"
          % (sf_id, lim_key, os.path.basename(args.engine),
             args.evalfile or "default net", args.nodes, args.workers,
             len(tasks), sum(1 for t in tasks if t[1] is not None)))

    results = {}
    interrupted = False
    try:
        for r in run_pool(tasks, args, sf_path, "build"):
            for k, v in r.get("new", {}).items():
                cache.put(k, lim_key, sf_id, v)
            if cache.pending >= 50:
                cache.commit()
            results[r["fen"]] = r
    except KeyboardInterrupt:
        interrupted = True
    finally:
        cache.close()

    # Measure, flag, group into runs per game.
    stats = Counter()
    per_tag = defaultdict(Counter)
    flagged = defaultdict(list)
    for m in todo:
        r = results.get(m["fen"])
        if r is None or "error" in r:
            stats["missing"] += 1
            continue
        if win((r["sf"]["cp"], r["sf"]["mate"])) < args.lost:
            stats["lost (skipped)"] += 1
            continue
        board = chess.Board(m["fen"])
        gap, sgap, loss = measure(r, args.engine_scale)
        tags = position_tags(board, r["sf"]["best"], m["phase"])
        kind = kind_of(gap, loss, args.threshold)
        stats["analysed"] += 1
        for t in tags + ["all"]:
            per_tag[t]["positions"] += 1
            if kind:
                per_tag[t]["flagged"] += 1
        if not kind:
            continue
        stats["flagged"] += 1
        flagged[id(m["game"])].append({
            "fen": m["fen"], "ply": m["ply"], "side": m["side"],
            "move_no": m["move_no"], "played": m["san"], "kind": kind,
            "tags": tags, "gap": gap, "sgap": sgap, "move_loss": loss,
            "blocked": blocked_pawns(board), "sf": r["sf"],
            "static": r["static"], "zscore": r["zscore"],
            "zbest": r["zbest"]})

    records = []
    for gid, fl in flagged.items():
        g = gmeta[gid]
        for p in pick_onsets(find_runs(fl, args.run_gap), args.max_per_game):
            records.append(make_record(p, g, args, sf_id, lim_key))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print_build_summary(records, stats, per_tag, args)
    if interrupted:
        print("PARTIAL: interrupted; rerun to finish (Stockfish results "
              "are cached)")
        return 130
    return 0


def print_build_summary(records, stats, per_tag, args):
    print()
    print("positions analysed: %d, flagged: %d (%.1f%%), lost skipped: %d,"
          " missing: %d" % (stats["analysed"], stats["flagged"],
                            100.0 * stats["flagged"] / max(1, stats["analysed"]),
                            stats["lost (skipped)"], stats["missing"]))
    print("written: %d positions (run onsets) -> %s" % (len(records),
                                                        args.out))
    print()
    print("Flag rate by tag (all analysed positions):")
    print("  %-12s %9s %8s %7s" % ("tag", "positions", "flagged", "rate"))
    for t in sorted(per_tag, key=lambda t: (t != "all", t)):
        c = per_tag[t]
        print("  %-12s %9d %8d %6.1f%%" % (
            t, c["positions"], c["flagged"],
            100.0 * c["flagged"] / max(1, c["positions"])))
    if records:
        kinds = Counter(r["kind"] for r in records)
        splits = Counter(r["split"] for r in records)
        opt = sum(1 for r in records if r["kind"] != "search" and r["gap"] > 0)
        ev = sum(1 for r in records if r["kind"] != "search")
        print()
        print("kept by kind: %s" % ", ".join(
            "%s %d" % kv for kv in sorted(kinds.items())))
        print("kept by split: %s" % ", ".join(
            "%s %d" % kv for kv in sorted(splits.items())))
        if ev:
            print("eval errors where Zimua is too optimistic: %d of %d"
                  % (opt, ev))


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def load_set(path, split):
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                if split == "all" or r["split"] == split:
                    recs.append(r)
    return recs


def cmd_score(args):
    recs = load_set(args.set, args.split)
    if not recs:
        sys.exit("no positions in %s (split %s)" % (args.set, args.split))
    sf_path = None
    if not args.no_move_loss:
        try:
            sf_path = find_stockfish(args.stockfish)
        except SystemExit:
            print("no Stockfish: move loss not measured (only matches)",
                  file=sys.stderr)
    by_fen = {r["fen"]: r for r in recs}
    tasks = [(r["fen"], dict(r["sf"]), {}) for r in recs]
    if sf_path is not None:
        sf_id = sf_identity(sf_path)
        lim_key = "depth=%d" % args.depth
        cache = ag.Cache(args.cache or os.path.join(
            os.path.dirname(os.path.abspath(args.set)),
            "analysis-cache.sqlite"))
        # Hand each worker the cached Stockfish results for every legal
        # successor, so re-scoring a move seen before costs no search.
        succ = {}
        for r in recs:
            b = chess.Board(r["fen"])
            for mv in b.legal_moves:
                b.push(mv)
                succ[ag.pos_key(b)] = r["fen"]
                b.pop()
        got = cache.get_many(succ.keys(), lim_key, sf_id)
        per_fen = defaultdict(dict)
        for k, v in got.items():
            per_fen[succ[k]][k] = v
        tasks = [(f, s, per_fen.get(f, {})) for f, s, _ in tasks]
    else:
        cache = None
    args.workers = max(1, args.workers)

    rows = []
    try:
        for r in run_pool(tasks, args, sf_path, "score"):
            if cache is not None:
                for k, v in r.get("new", {}).items():
                    cache.put(k, lim_key, sf_id, v)
                cache.commit()
            rec = by_fen[r["fen"]]
            gap, sgap, loss = measure(r, args.engine_scale)
            rows.append({"rec": rec, "gap": gap, "sgap": sgap, "loss": loss,
                         "match": r["zbest"] == rec["sf"]["best"],
                         "zbest": r["zbest"]})
    except KeyboardInterrupt:
        print("interrupted: scoring what is finished", file=sys.stderr)
    finally:
        if cache is not None:
            cache.close()

    report = score_report(rows, args)
    print(report["text"])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report["summary"], f, indent=2)
    return 0


def _agg(rows, threshold):
    n = len(rows)
    if not n:
        return None
    gaps = [abs(r["gap"]) for r in rows]
    sg = [abs(r["sgap"]) for r in rows if r["sgap"] is not None]
    losses = [r["loss"] for r in rows if r["loss"] is not None]
    # "solved": the engine now agrees with Stockfish on what made the
    # position a disagreement (eval kind: gap; search kind: move loss).
    solved = 0
    for r in rows:
        k = r["rec"]["kind"]
        ok_e = abs(r["gap"]) < threshold
        ok_s = r["loss"] is not None and r["loss"] < threshold
        if (k == "eval" and ok_e) or (k == "search" and ok_s) or \
                (k == "both" and ok_e and ok_s):
            solved += 1
    return {
        "n": n,
        "solved_pct": 100.0 * solved / n,
        "mean_abs_gap": sum(gaps) / n,
        "mean_signed_gap": sum(r["gap"] for r in rows) / n,
        "mean_abs_static_gap": sum(sg) / len(sg) if sg else None,
        "best_move_pct": 100.0 * sum(r["match"] for r in rows) / n,
        "mean_move_loss": sum(losses) / len(losses) if losses else None,
    }


def score_report(rows, args):
    groups = {"all": rows}
    for k in ("eval", "search", "both"):
        groups["kind:" + k] = [r for r in rows if r["rec"]["kind"] == k]
    tags = sorted({t for r in rows for t in r["rec"].get("tags", [])})
    for t in tags:
        groups["tag:" + t] = [r for r in rows if t in r["rec"]["tags"]]
    summary = {"set": args.set, "split": args.split,
               "engine": os.path.basename(args.engine),
               "evalfile": args.evalfile, "nodes": args.nodes,
               "threshold": args.threshold, "groups": {}}
    L = ["", "Disagreement set %s (split %s): %s, %s, %d nodes"
         % (args.set, args.split, os.path.basename(args.engine),
            args.evalfile or "default net", args.nodes),
         "solved = now within %g win%% of Stockfish on what flagged it; "
         "gap = Zimua search vs Stockfish (win%%, + = optimistic)"
         % args.threshold, "",
         "%-16s %5s %7s %8s %8s %8s %7s %8s" % (
             "group", "n", "solved", "|gap|", "gap", "|static|", "bm%",
             "mv-loss")]

    def f(x, fmt="%.1f"):
        return "-" if x is None else fmt % x

    for name, rs in groups.items():
        a = _agg(rs, args.threshold)
        if a is None:
            continue
        summary["groups"][name] = a
        L.append("%-16s %5d %6.1f%% %8s %8s %8s %6.1f%% %8s" % (
            name, a["n"], a["solved_pct"], f(a["mean_abs_gap"]),
            f(a["mean_signed_gap"], "%+.1f"), f(a["mean_abs_static_gap"]),
            a["best_move_pct"], f(a["mean_move_loss"])))
    return {"text": "\n".join(L), "summary": summary}


# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build and score a set of positions where Zimua and "
                    "Stockfish disagree.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build a set from PGN games")
    b.add_argument("inputs", nargs="+", metavar="PGN",
                   help="PGN files, directories or globs")
    b.add_argument("--out", default="disagreements.jsonl")
    b.add_argument("--players", default="Zimua",
                   help="regex for the player whose positions are used "
                        "(default 'Zimua')")
    b.add_argument("--results", default="loss,draw",
                   help="game results for that player to take positions "
                        "from: any of win,draw,loss (default loss,draw)")
    b.add_argument("--skip-plies", type=int, default=None,
                   help="opening plies to skip (default: the book, "
                        "detected as in analyze_games.py)")
    b.add_argument("--lost", type=float, default=DEFAULT_LOST,
                   help="skip positions where Stockfish gives the mover "
                        "less than this win%% (default %g)" % DEFAULT_LOST)
    b.add_argument("--run-gap", type=int, default=8,
                   help="max plies between flagged positions of one run "
                        "(default 8)")
    b.add_argument("--max-per-game", type=int, default=3,
                   help="runs kept per game, worst first (default 3; "
                        "0 = all)")
    b.add_argument("--test-fraction", type=float, default=0.5,
                   help="share of games whose positions go to the test "
                        "split (default 0.5)")
    add_common(b)

    s = sub.add_parser("score", help="measure an engine on a set")
    s.add_argument("set", help="a .jsonl written by build")
    s.add_argument("--split", default="test",
                   choices=("test", "train", "all"))
    s.add_argument("--no-move-loss", action="store_true",
                   help="skip Stockfish (best-move match only)")
    s.add_argument("--json", default=None,
                   help="also write the summary as JSON")
    add_common(s)

    args = ap.parse_args(argv)
    if args.cmd == "build":
        return cmd_build(args)
    return cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
