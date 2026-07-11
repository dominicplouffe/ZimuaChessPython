#!/usr/bin/env python3
"""Engine-vs-engine match runner for testing Zimua changes.

Plays two UCI engine files against each other and reports the score with an
Elo estimate, so a change can be judged as a gain or a loss. Requires
python-chess for refereeing (pip install python-chess) — the engines
themselves need nothing.

Usage:
    python match.py                                  # main.py vs newest frozen version
    python match.py --e1 main.py --e2 versions/zimua-1.0.py --games 200
    python match.py --movetime 200 --pgn match.pgn
    python match.py --python1 pypy3 --python2 python3   # interpreter comparison

Games are played in color-swapped pairs from a built-in book of short
opening lines, refereed move-by-move (an illegal move or crash loses the
game). Long lopsided or dead-drawn games are adjudicated early using both
engines' reported scores.
"""

import argparse
import math
import subprocess
import sys
import time

try:
    import chess
    import chess.pgn
except ImportError:
    sys.exit("match.py needs python-chess for refereeing:\n"
             "  .venv/bin/pip install python-chess\n"
             "then run with .venv/bin/python match.py ...")

# Short opening lines (UCI coordinate moves) for game variety; each is used
# twice per pair, with colors swapped. Validated at startup.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",            # Ruy Lopez
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",            # Italian
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4",            # Scotch
    "e2e4 e7e5 g1f3 g8f6",                      # Petroff
    "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5",            # Vienna
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",  # Sicilian Najdorf setup
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6",  # Sicilian Taimanov
    "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6",            # Closed Sicilian
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",            # French Classical
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5",            # French Advance
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5",  # Caro-Kann Classical
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5",            # Caro-Kann Advance
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",            # Scandinavian
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6",            # Pirc
    "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6",            # Alekhine
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",            # QGD
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6",            # QGA
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",            # Slav
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6",  # Semi-Slav
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",            # King's Indian
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5",            # Grunfeld
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",            # Nimzo-Indian
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",            # Queen's Indian
    "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5",            # London
    "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6",            # Benoni
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6",            # Dutch
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",            # English, Four Knights
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6",            # English, Symmetric
    "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6",            # Reti
    "g1f3 g8f6 g2g3 g7g6 f1g2 f8g7",            # King's Indian Attack
]

WIN_ADJ_SCORE = 700    # centipawns, from white's perspective
WIN_ADJ_PLIES = 4      # consecutive plies both engines must agree
DRAW_ADJ_SCORE = 15
DRAW_ADJ_PLIES = 8
DRAW_ADJ_MIN_PLY = 100
MATE_SCORE = 30000


class EngineProc:
    """One UCI engine subprocess."""

    def __init__(self, path, interpreter, movetime_ms):
        self.path = path
        self.interpreter = interpreter
        self.movetime_ms = movetime_ms
        self.name = path
        self.proc = None
        self.last_score = None  # cp from the mover's perspective

    def start(self):
        self.proc = subprocess.Popen(
            [self.interpreter, self.path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        for line in self.read_until("uciok", timeout=15):
            if line.startswith("id name "):
                self.name = line[8:].strip()
        self.send("isready")
        self.read_until("readyok", timeout=15)

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def read_until(self, token, timeout):
        lines = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("%s: engine closed stdout" % self.name)
            line = line.strip()
            lines.append(line)
            if line.startswith(token):
                return lines
        raise RuntimeError("%s: timeout waiting for %s" % (self.name, token))

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok", timeout=15)
        self.last_score = None

    def bestmove(self, moves):
        pos = "position startpos"
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        self.send("go movetime %d" % self.movetime_ms)
        lines = self.read_until("bestmove",
                                timeout=self.movetime_ms / 1000.0 + 10)
        for line in lines:
            if line.startswith("info") and " score " in line:
                toks = line.split()
                i = toks.index("score")
                if toks[i + 1] == "cp":
                    self.last_score = int(toks[i + 2])
                elif toks[i + 1] == "mate":
                    n = int(toks[i + 2])
                    self.last_score = MATE_SCORE - abs(n) if n > 0 \
                        else -MATE_SCORE + abs(n)
        return lines[-1].split()[1]

    def quit(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def restart(self):
        self.quit()
        self.start()


def play_game(white, black, opening_moves, max_plies):
    """Returns (result_for_white, reason, board). result: 1, 0.5 or 0."""
    board = chess.Board()
    moves = []
    for mv in opening_moves:
        board.push(chess.Move.from_uci(mv))
        moves.append(mv)
    white.new_game()
    black.new_game()

    win_streak = draw_streak = 0
    while True:
        if board.is_game_over(claim_draw=True):
            result = board.result(claim_draw=True)
            return ({"1-0": 1.0, "0-1": 0.0}.get(result, 0.5),
                    "rules: " + result, board)
        if len(moves) >= max_plies:
            return 0.5, "adjudicated: max game length", board

        engine = white if board.turn == chess.WHITE else black
        try:
            mv = engine.bestmove(moves)
        except RuntimeError as exc:
            engine.restart()
            return ((0.0, "forfeit: white engine error (%s)" % exc, board)
                    if engine is white else
                    (1.0, "forfeit: black engine error (%s)" % exc, board))
        move = chess.Move.from_uci(mv) if mv != "0000" else None
        if move is None or move not in board.legal_moves:
            return ((0.0, "forfeit: illegal move %s by white" % mv, board)
                    if engine is white else
                    (1.0, "forfeit: illegal move %s by black" % mv, board))
        board.push(move)
        moves.append(mv)

        # Adjudication on the engines' own scores. Each engine reports from
        # the side-to-move perspective of its own search, so the white
        # engine's score is already white-perspective and black's is negated.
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
                return 1.0, "adjudicated: both agree white wins", board
            if win_streak <= -WIN_ADJ_PLIES:
                return 0.0, "adjudicated: both agree black wins", board
            if (len(moves) >= DRAW_ADJ_MIN_PLY
                    and abs(ws) <= DRAW_ADJ_SCORE
                    and abs(bs) <= DRAW_ADJ_SCORE):
                draw_streak += 1
                if draw_streak >= DRAW_ADJ_PLIES:
                    return 0.5, "adjudicated: dead draw", board
            else:
                draw_streak = 0


def elo_stats(results):
    """results: list of per-game scores for engine 1 (1 / 0.5 / 0)."""
    n = len(results)
    wins = results.count(1.0)
    losses = results.count(0.0)
    draws = n - wins - losses
    score = sum(results) / n

    def to_elo(s):
        s = min(max(s, 1e-6), 1 - 1e-6)
        return -400 * math.log10(1 / s - 1)

    elo = to_elo(score)
    if n > 1:
        var = sum((r - score) ** 2 for r in results) / (n - 1)
        margin = 1.96 * math.sqrt(var / n)
        lo, hi = to_elo(score - margin), to_elo(score + margin)
    else:
        lo = hi = elo
    los = 0.5 * (1 + math.erf((wins - losses) / math.sqrt(2 * max(wins + losses, 1)))) \
        if wins + losses else 0.5
    return wins, losses, draws, score, elo, lo, hi, los


def newest_version(root_versions="versions"):
    import glob
    import os
    files = sorted(glob.glob(os.path.join(root_versions, "zimua-*.py")))
    return files[-1] if files else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1", default="main.py", help="engine 1 (the candidate)")
    ap.add_argument("--e2", default=None,
                    help="engine 2 (the baseline; default: newest versions/zimua-*.py)")
    ap.add_argument("--python1", default=sys.executable)
    ap.add_argument("--python2", default=sys.executable)
    ap.add_argument("--games", type=int, default=20,
                    help="total games (rounded down to pairs); use 200+ for a verdict")
    ap.add_argument("--movetime", type=int, default=100, help="ms per move")
    ap.add_argument("--max-plies", type=int, default=250)
    ap.add_argument("--pgn", default=None, help="write games to this PGN file")
    args = ap.parse_args()

    e2_path = args.e2 or newest_version()
    if not e2_path:
        sys.exit("no frozen versions found; create one with: python snapshot.py <ver>")

    for line in OPENINGS:  # validate the book
        b = chess.Board()
        for mv in line.split():
            b.push(chess.Move.from_uci(mv))

    e1 = EngineProc(args.e1, args.python1, args.movetime)
    e2 = EngineProc(e2_path, args.python2, args.movetime)
    e1.start()
    e2.start()
    print("match: %s (e1) vs %s (e2), %d games, movetime %dms" %
          (e1.name, e2.name, args.games // 2 * 2, args.movetime), flush=True)

    results = []
    pgn_games = []
    t0 = time.time()
    try:
        for pair in range(args.games // 2):
            opening = OPENINGS[pair % len(OPENINGS)].split()
            for e1_is_white in (True, False):
                white, black = (e1, e2) if e1_is_white else (e2, e1)
                res_w, reason, board = play_game(white, black, opening,
                                                 args.max_plies)
                res_e1 = res_w if e1_is_white else 1.0 - res_w
                results.append(res_e1)
                w, l, d, score, elo, lo, hi, los = elo_stats(results)
                print("game %3d  %s as %s: %-4s (%s, %d plies)   "
                      "running +%d -%d =%d  elo %+.0f" %
                      (len(results), e1.name,
                       "white" if e1_is_white else "black",
                       {1.0: "win", 0.5: "draw", 0.0: "loss"}[res_e1],
                       reason, board.ply(), w, l, d, elo), flush=True)
                if args.pgn:
                    game = chess.pgn.Game.from_board(board)
                    game.headers["White"] = white.name
                    game.headers["Black"] = black.name
                    game.headers["Result"] = {1.0: "1-0", 0.5: "1/2-1/2",
                                              0.0: "0-1"}[res_w]
                    game.headers["Round"] = str(len(results))
                    pgn_games.append(game)
    except KeyboardInterrupt:
        print("\ninterrupted — reporting the games played so far")
    finally:
        e1.quit()
        e2.quit()

    if not results:
        sys.exit("no games completed")
    if args.pgn and pgn_games:
        with open(args.pgn, "w") as f:
            for g in pgn_games:
                print(g, file=f, end="\n\n")
        print("wrote %d games to %s" % (len(pgn_games), args.pgn))

    w, l, d, score, elo, lo, hi, los = elo_stats(results)
    n = len(results)
    print()
    print("=" * 60)
    print("result for %s vs %s after %d games (%.1f min):" %
          (e1.name, e2.name, n, (time.time() - t0) / 60))
    print("  +%d -%d =%d   score %.1f%%" % (w, l, d, score * 100))
    print("  elo %+.0f  (95%% CI %+.0f .. %+.0f)   LOS %.0f%%" %
          (elo, lo, hi, los * 100))
    if lo > 0:
        verdict = "GAIN — the candidate is stronger"
    elif hi < 0:
        verdict = "REGRESSION — the candidate is weaker"
    else:
        verdict = "INCONCLUSIVE — difference is within noise; play more games"
    print("  verdict: %s" % verdict)
    print("=" * 60)


if __name__ == "__main__":
    main()
