#!/usr/bin/env python3
"""Run a UCI engine on an EPD test suite and count how often it avoids the
suite's bad moves (am) and finds its best moves (bm).

Meant for suites of positions where Zimua went wrong in real games, such as
the one built from its Lichess games, to see whether a new net or search
change still makes the same mistakes:

    .venv/bin/python epd_suite.py data/zimua-mistakes.epd --movetime 6000
    .venv/bin/python epd_suite.py suite.epd --e versions/zimua-1.11.py \\
        --python pypy3 --workers 4 --option EvalFile=nnue/candidate.nnue

A position counts as solved when the engine's move is none of its "am"
moves and, if it has "bm" moves, one of them. The report gives both rates;
--csv writes the engine's move for every position, to compare two runs
position by position. Needs python-chess (.venv).
"""

import argparse
import concurrent.futures as cf
import csv
import os
import sys

try:
    import chess
    import chess.engine
except ImportError:
    sys.exit("epd_suite.py needs python-chess:\n"
             "  .venv/bin/pip install -r requirements.txt")


def read_suite(path):
    items = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            board, ops = chess.Board.from_epd(line)
            am, bm = ops.get("am", []), ops.get("bm", [])
            if not am and not bm:
                continue
            items.append({"line": n, "board": board, "am": list(am),
                          "bm": list(bm), "id": str(ops.get("id", n))})
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("epd", help="EPD file with am and/or bm operations")
    ap.add_argument("--e", default="main.py", help="engine file (default "
                    "main.py)")
    ap.add_argument("--python", default="pypy3", help="interpreter for the "
                    "engine (default pypy3)")
    ap.add_argument("--movetime", type=int, default=5000,
                    help="ms per position (default 5000)")
    ap.add_argument("--nodes", type=int, default=0,
                    help="fixed nodes per position instead of --movetime")
    ap.add_argument("--option", action="append", default=[],
                    metavar="NAME=VALUE", help="UCI option, repeatable")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count()
                                                           or 2) // 2),
                    help="engines run at once (default: half the cores)")
    ap.add_argument("--csv", default=None, help="write one row a position")
    args = ap.parse_args(argv)

    options = {}
    for o in args.option:
        if "=" not in o:
            ap.error("--option wants NAME=VALUE: %r" % o)
        k, v = o.split("=", 1)
        options[k] = v
    items = read_suite(args.epd)
    if not items:
        sys.exit("no positions with am/bm in %s" % args.epd)
    limit = (chess.engine.Limit(nodes=args.nodes) if args.nodes
             else chess.engine.Limit(time=args.movetime / 1000.0))
    engine_cmd = [args.python, os.path.abspath(args.e)]
    cwd = os.path.dirname(os.path.abspath(args.e))

    def run(chunk):
        eng = chess.engine.SimpleEngine.popen_uci(engine_cmd, cwd=cwd)
        try:
            if options:
                eng.configure(options)
            out = []
            for it in chunk:
                # A new game per position: no hash or history carried over.
                res = eng.play(it["board"], limit, game=object())
                out.append((it, res.move))
            return out
        finally:
            eng.quit()

    chunks = [items[i::args.workers] for i in range(args.workers)]
    results = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for part in ex.map(run, chunks):
            results.extend(part)
    results.sort(key=lambda r: r[0]["line"])

    solved = avoided = found = with_am = with_bm = 0
    rows = []
    for it, move in results:
        av = move not in it["am"]
        fb = move in it["bm"] if it["bm"] else None
        ok = av and fb is not False
        solved += ok
        if it["am"]:
            with_am += 1
            avoided += av
        if it["bm"]:
            with_bm += 1
            found += bool(fb)
        b = it["board"]
        rows.append({"id": it["id"], "fen": b.fen(), "played": b.san(move),
                     "am": " ".join(b.san(m) for m in it["am"]),
                     "bm": " ".join(b.san(m) for m in it["bm"]),
                     "avoided_am": int(av), "found_bm": "" if fb is None
                     else int(fb), "solved": int(ok)})
    n = len(results)
    print("%s: %d positions, %s per position" % (
        args.epd, n, ("%d nodes" % args.nodes) if args.nodes
        else ("%d ms" % args.movetime)))
    print("  solved          %3d / %d  (%.0f%%)" % (solved, n, 100.0 * solved / n))
    if with_am:
        print("  avoided am      %3d / %d  (%.0f%%)" % (
            avoided, with_am, 100.0 * avoided / with_am))
    if with_bm:
        print("  found bm        %3d / %d  (%.0f%%)" % (
            found, with_bm, 100.0 * found / with_bm))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("csv: %s" % args.csv)


if __name__ == "__main__":
    main()
