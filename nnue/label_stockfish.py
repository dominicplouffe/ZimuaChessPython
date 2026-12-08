"""Relabel training positions with Stockfish evaluations.

Reads position files written by nnue/datagen.py ("<fen>;<score>;<result>"),
asks Stockfish to evaluate each position, and writes the same format with
the score replaced by Stockfish's. The game result is kept as-is (it is
the result of the Zimua self-play game the position came from; use
`train.py --wdl 0` to train on the Stockfish score alone).

Needs python-chess (.venv) and a Stockfish binary. Meant to run on a
machine with many cores:

    .venv/bin/python nnue/label_stockfish.py \\
        --input data/gen1 --out data/gen1-sf.txt \\
        --stockfish /usr/games/stockfish --depth 9 --workers 16

Output score is in centipawns from the side to move's perspective, as
Stockfish reports it. Positions are dropped when Stockfish sees a forced
mate or |score| > --max-cp, and (unless --keep-tactical) when Stockfish's
best move is a capture or promotion, i.e. the position is not quiet.

Interrupted runs resume: input positions already present in --out are
skipped. Identical input FENs (ignoring the move counters) are labelled
once; the first occurrence's game result is kept.
"""

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time

try:
    import chess
    import chess.engine
except ImportError:
    sys.exit("label_stockfish.py needs python-chess:\n"
             "  .venv/bin/pip install -r requirements.txt")


def fen_key(fen):
    """FEN without the halfmove/fullmove counters, for deduplication."""
    return " ".join(fen.split()[:4])


def input_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.txt"))))
        else:
            files.extend(sorted(glob.glob(p)))
    return files


def read_positions(files, done_keys):
    seen = set(done_keys)
    out = []
    for path in files:
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split(";")
                if len(parts) != 3:
                    continue  # partial line from a running datagen
                fen, _, result = parts
                key = fen_key(fen)
                if key in seen:
                    continue
                seen.add(key)
                out.append((fen, result))
    return out


# -- worker process -----------------------------------------------------------

_engine = None
_limit = None
_opts = None


def _init(args):
    global _engine, _limit, _opts
    _opts = args
    _engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    _engine.configure({"Threads": 1, "Hash": args.hash})
    if args.nodes:
        _limit = chess.engine.Limit(nodes=args.nodes)
    else:
        _limit = chess.engine.Limit(depth=args.depth)


def _label(item):
    fen, result = item
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        return None
    # Fresh hash per position so labels don't depend on processing order.
    info = _engine.analyse(board, _limit, game=object())
    score = info["score"].pov(board.turn)
    if score.is_mate():
        return None
    cp = score.score()
    if cp is None or abs(cp) > _opts.max_cp:
        return None
    if not _opts.keep_tactical:
        pv = info.get("pv")
        if pv:
            move = pv[0]
            if board.is_capture(move) or move.promotion:
                return None
    return "%s;%d;%s\n" % (fen, cp, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", nargs="+", required=True,
                    help="datagen output directories, files or globs")
    ap.add_argument("--out", required=True, help="output file (appended)")
    ap.add_argument("--stockfish", default="stockfish",
                    help="path to the Stockfish binary")
    ap.add_argument("--depth", type=int, default=9,
                    help="search depth per position (default 9)")
    ap.add_argument("--nodes", type=int, default=0,
                    help="node limit per position instead of --depth")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel Stockfish processes (1 thread each)")
    ap.add_argument("--hash", type=int, default=16,
                    help="Stockfish hash MB per worker")
    ap.add_argument("--max-cp", type=int, default=3000,
                    help="drop positions with |score| above this")
    ap.add_argument("--keep-tactical", action="store_true",
                    help="keep positions whose best move is a capture")
    ap.add_argument("--limit", type=int, default=0,
                    help="label at most this many new positions")
    args = ap.parse_args()

    files = input_files(args.input)
    if not files:
        sys.exit("no input files found")

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                parts = line.split(";")
                if len(parts) == 3:
                    done.add(fen_key(parts[0]))
    # Positions already in --out are skipped; to also skip ones that were
    # dropped (mate/tactical) on a previous run we would need a log; those
    # are cheap enough to re-evaluate.
    todo = read_positions(files, done)
    if args.limit:
        todo = todo[:args.limit]
    print("%d input files, %d already labelled, %d to label" % (
        len(files), len(done), len(todo)), flush=True)
    if not todo:
        return

    start = time.time()
    kept = 0
    with open(args.out, "a") as out, \
            mp.Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, line in enumerate(pool.imap(_label, todo, chunksize=64), 1):
            if line:
                out.write(line)
                kept += 1
            if i % 10000 == 0 or i == len(todo):
                out.flush()
                rate = i / max(time.time() - start, 1e-9)
                eta = (len(todo) - i) / max(rate, 1e-9)
                print("%d/%d labelled, %d kept, %.0f pos/s, eta %.0f min" % (
                    i, len(todo), kept, rate, eta / 60), flush=True)


if __name__ == "__main__":
    main()
