"""Training positions and self-play start positions from PGN games.

Reads finished games (for example a Lichess export of Zimua's games:
https://lichess.org/api/games/user/Zimua) and writes:

  --out FILE     positions in nnue/datagen.py's format, "<fen>;0;<result>",
                 with the game's real result (WHITE's point of view) and a
                 placeholder score of 0, to be scored by
                 nnue/label_stockfish.py
  --starts FILE  one FEN per line, for nnue/datagen.py --start-fens

Both keep only positions with --min-men..--max-men pieces (kings
included) and skip, as datagen does, positions where the side to move is
in check or where the move played next is a capture or promotion. Identical
positions (move counters ignored) are written once. --skip-plies leaves out
the opening (for example the book moves).

    .venv/bin/python nnue/pgn_positions.py games.pgn --min-men 15 \\
        --max-men 28 --out data/lichess.txt --starts data/starts.txt \\
        --starts-min-men 18 --starts-max-men 30
    .venv/bin/python nnue/label_stockfish.py --input data/lichess.txt \\
        --out data/lichess-sf.txt --stockfish /usr/games/stockfish --depth 12

Needs python-chess (.venv).
"""

import argparse
import re
import sys

try:
    import chess
    import chess.pgn
except ImportError:
    sys.exit("pgn_positions.py needs python-chess:\n"
             "  .venv/bin/pip install -r requirements.txt")

RESULTS = {"1-0": "1", "0-1": "0", "1/2-1/2": "0.5"}


def fen_key(fen):
    """FEN without the halfmove/fullmove counters, for deduplication."""
    return " ".join(fen.split()[:4])


def game_positions(game, skip_plies=0):
    """Yield (fen, men, quiet) for each position of the game's main line
    that has a next move, from ply skip_plies on. quiet is False when the
    side to move is in check or the next move is a capture or promotion."""
    board = game.board()
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= skip_plies:
            quiet = not (board.is_check() or board.is_capture(move)
                         or move.promotion)
            yield board.fen(), chess.popcount(board.occupied), quiet
        board.push(move)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pgn", nargs="+", help="PGN files")
    ap.add_argument("--out", help="positions file (datagen format)")
    ap.add_argument("--starts", help="start-position file (one FEN a line)")
    ap.add_argument("--min-men", type=int, default=2)
    ap.add_argument("--max-men", type=int, default=32)
    ap.add_argument("--starts-min-men", type=int, default=None,
                    help="piece window for --starts (default: --min-men)")
    ap.add_argument("--starts-max-men", type=int, default=None,
                    help="... (default: --max-men)")
    ap.add_argument("--skip-plies", type=int, default=0,
                    help="leave out the first N plies of every game")
    ap.add_argument("--player", default=None, metavar="REGEX",
                    help="only games with a player whose name matches")
    args = ap.parse_args(argv)
    if not args.out and not args.starts:
        ap.error("give --out and/or --starts")
    smin = args.min_men if args.starts_min_men is None else args.starts_min_men
    smax = args.max_men if args.starts_max_men is None else args.starts_max_men
    player = re.compile(args.player) if args.player else None

    out = open(args.out, "w") if args.out else None
    starts = open(args.starts, "w") if args.starts else None
    seen_out, seen_starts = set(), set()
    games = skipped = 0
    try:
        for path in args.pgn:
            with open(path, encoding="utf-8", errors="replace") as f:
                while True:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    h = game.headers
                    result = RESULTS.get(h.get("Result", "*"))
                    if result is None or game.errors or \
                            h.get("Variant", "Standard") not in (
                                "Standard", "From Position"):
                        skipped += 1
                        continue
                    if player and not (player.search(h.get("White", ""))
                                       or player.search(h.get("Black", ""))):
                        skipped += 1
                        continue
                    games += 1
                    for fen, men, quiet in game_positions(game,
                                                          args.skip_plies):
                        if not quiet:
                            continue
                        key = fen_key(fen)
                        if out and args.min_men <= men <= args.max_men \
                                and key not in seen_out:
                            seen_out.add(key)
                            out.write("%s;0;%s\n" % (fen, result))
                        if starts and smin <= men <= smax \
                                and key not in seen_starts:
                            seen_starts.add(key)
                            starts.write(fen + "\n")
    finally:
        for f in (out, starts):
            if f:
                f.close()
    print("%d games read (%d skipped): %d positions, %d start positions"
          % (games, skipped, len(seen_out), len(seen_starts)))


if __name__ == "__main__":
    main()
