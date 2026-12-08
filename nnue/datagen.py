"""Self-play training-data generator for Zimua's neural-network evaluation.

Plays Zimua against itself from randomised openings and records quiet
positions together with the search score and the final game result. The
output is the training set for nnue/train.py.

Run under PyPy for speed (no third-party packages needed):

    pypy3 nnue/datagen.py --out data/gen1 --workers 4 --nodes 6000 --hours 6

Self-play uses the hand-crafted evaluation unless --eval names a network
(main.py otherwise auto-loads nnue/zimua.nnue on import).

Each worker appends to <out>/w<N>-s<seed>.txt, one position per line:

    <fen>;<score>;<result>

  score   search score in centipawns from the side to move's perspective
  result  final game result from WHITE's perspective: 1, 0.5 or 0

Positions are skipped when they are poor evaluation targets: the side to
move is in check, the chosen move is a capture or promotion (the score
reflects tactics in progress, not the position), or the score is a mate.
"""

import argparse
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
import main as engine  # noqa: E402

MATE_CUTOFF = 3000          # skip/adjudicate beyond this many centipawns
ADJ_WIN_SCORE = 2000        # |score| that counts toward a win adjudication
ADJ_WIN_PLIES = 6           # ... for this many consecutive plies
ADJ_DRAW_SCORE = 10         # |score| that counts toward a draw adjudication
ADJ_DRAW_PLIES = 16         # ... for this many consecutive plies
ADJ_DRAW_MIN_PLY = 80       # ... only after this game ply
MAX_GAME_PLIES = 400


def random_opening(pos, rng, plies):
    """Play `plies` random legal moves. Returns False if the game ended."""
    for _ in range(plies):
        legal = pos.gen_legal()
        if not legal:
            return False
        pos.make(rng.choice(legal))
    return bool(pos.gen_legal())


def play_game(searcher, rng, nodes, depth):
    """Play one self-play game. Returns (records, result) where records is a
    list of (fen, stm_score) and result is from white's perspective."""
    pos = engine.Position()
    plies = 8 + (1 if rng.random() < 0.5 else 0)
    if not random_opening(pos, rng, plies):
        return [], None
    # Reset the undo stacks so the game history starts here; keeps memory
    # small and makes repetition detection only see the actual game.
    pos = engine.Position(pos.to_fen())
    searcher.new_game()

    records = []
    win_run = 0
    draw_run = 0
    game_ply = 0
    result = None
    while True:
        legal = pos.gen_legal()
        if not legal:
            if pos.in_check():
                result = 0.0 if pos.side == engine.WHITE else 1.0
            else:
                result = 0.5
            break
        if pos.halfmove >= 100 or pos.is_threefold() \
                or pos.insufficient_material():
            result = 0.5
            break
        if game_ply >= MAX_GAME_PLIES:
            result = 0.5
            break

        move, score = searcher.search(pos, max_depth=depth, node_limit=nodes,
                                      info=False)
        if not move:
            move = legal[0]

        # White-relative score, for adjudication.
        wscore = score if pos.side == engine.WHITE else -score
        if abs(score) < MATE_CUTOFF and not pos.in_check():
            to = (move >> 7) & 127
            is_capture = pos.board[to] != engine.EMPTY \
                or (move >> 17) == engine.FLAG_EP
            is_promo = (move >> 14) & 7
            if not is_capture and not is_promo:
                records.append((pos.to_fen(), score))

        if abs(wscore) >= ADJ_WIN_SCORE:
            win_run += 1
            if win_run >= ADJ_WIN_PLIES:
                result = 1.0 if wscore > 0 else 0.0
                break
        else:
            win_run = 0
        if game_ply >= ADJ_DRAW_MIN_PLY and abs(wscore) <= ADJ_DRAW_SCORE:
            draw_run += 1
            if draw_run >= ADJ_DRAW_PLIES:
                result = 0.5
                break
        else:
            draw_run = 0

        pos.make(move)
        game_ply += 1
        # Keep the TT bounded (datagen runs for hours).
        if len(searcher.tt) > searcher.tt_limit:
            searcher.tt.clear()
    return records, result


def select_eval(spec):
    """Activate the evaluation self-play should use: 'hce' (hand-crafted)
    or a path to a .nnue file."""
    if spec == "hce":
        engine.set_network(None)
    else:
        engine.set_network(engine.load_network(spec))


def worker(idx, args, seed):
    select_eval(args.eval)
    rng = random.Random(seed)
    searcher = engine.Searcher()
    searcher.tt_limit = args.tt_mb * 1024 * 1024 // searcher.TT_ENTRY_BYTES
    path = os.path.join(args.out, "w%d-s%d.txt" % (idx, seed))
    deadline = time.time() + args.hours * 3600 if args.hours else None
    games = positions = 0
    with open(path, "a") as f:
        while True:
            if deadline is not None and time.time() >= deadline:
                break
            if args.positions and positions >= args.positions:
                break
            records, result = play_game(searcher, rng, args.nodes, args.depth)
            if result is None:
                continue
            res = "1" if result == 1.0 else ("0" if result == 0.0 else "0.5")
            for fen, score in records:
                f.write("%s;%d;%s\n" % (fen, score, res))
            f.flush()
            games += 1
            positions += len(records)
            if games % 20 == 0:
                print("worker %d: %d games, %d positions" % (
                    idx, games, positions), flush=True)
    print("worker %d done: %d games, %d positions" % (idx, games, positions),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--nodes", type=int, default=6000,
                    help="node limit per move (default 6000)")
    ap.add_argument("--depth", type=int, default=engine.MAX_PLY,
                    help="depth limit per move (default: none)")
    ap.add_argument("--hours", type=float, default=0,
                    help="stop after this many hours (0 = no limit)")
    ap.add_argument("--positions", type=int, default=0,
                    help="stop each worker after this many positions")
    ap.add_argument("--tt-mb", type=int, default=64,
                    help="transposition table MB per worker")
    ap.add_argument("--eval", default="hce",
                    help="evaluation for self-play: 'hce' (default) or a "
                         "path to a .nnue network")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed (default: random)")
    args = ap.parse_args()
    if not args.hours and not args.positions:
        ap.error("give --hours and/or --positions")
    select_eval(args.eval)  # fail fast on a bad --eval path
    os.makedirs(args.out, exist_ok=True)
    base = args.seed if args.seed is not None else random.randrange(1 << 30)
    procs = []
    for i in range(args.workers):
        p = mp.Process(target=worker, args=(i, args, base + i))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
