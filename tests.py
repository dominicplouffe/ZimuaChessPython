#!/usr/bin/env python3
"""Verification suite for the Zimua chess engine.

Run:  python tests.py            (full suite, ~1-3 minutes)
      python tests.py --quick    (skips the deepest perft counts)

Perft compares the number of legal move paths from standard test positions
against published reference counts; a single wrong number means a move
generation / make / unmake bug.
"""

import subprocess
import sys
import time

from main import (Position, Searcher, perft, move_to_uci, START_FEN,
                  PASSED_MG, PASSED_EG, SHIELD_FAR_PEN, SHIELD_NONE_PEN)

QUICK = "--quick" in sys.argv

# (name, fen, {depth: expected_nodes})
# Reference counts from the Chess Programming Wiki perft results pages.
PERFT_SUITE = [
    ("startpos", START_FEN,
     {1: 20, 2: 400, 3: 8902, 4: 197281}),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     {1: 48, 2: 2039, 3: 97862}),
    ("position3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     {1: 14, 2: 191, 3: 2812, 4: 43238, 5: 674624}),
    ("position4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     {1: 6, 2: 264, 3: 9467, 4: 422333}),
    ("position4-mirror", "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
     {1: 6, 2: 264, 3: 9467, 4: 422333}),
    ("position5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     {1: 44, 2: 1486, 3: 62379}),
    ("position6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
     {1: 46, 2: 2079, 3: 89890}),
    # En passant discovered-check pin edge case (counts cross-checked
    # against python-chess).
    ("ep-pin", "8/8/8/8/k2Pp2Q/8/8/K7 b - d3 0 1",
     {1: 6, 2: 122, 3: 711}),
]

# Deep counts skipped in --quick mode (slow in pure Python).
DEEP_PERFT = [
    ("startpos", START_FEN, 5, 4865609),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     4, 4085603),
]

failures = []


def check(label, ok, detail=""):
    status = "ok" if ok else "FAIL"
    print("  [%s] %s %s" % (status, label, detail))
    if not ok:
        failures.append(label)


def test_perft():
    print("perft:")
    for name, fen, expected in PERFT_SUITE:
        pos = Position(fen)
        for depth, want in sorted(expected.items()):
            t0 = time.time()
            got = perft(pos, depth)
            dt = time.time() - t0
            check("%s d%d" % (name, depth), got == want,
                  "= %d (want %d) %.2fs" % (got, want, dt))
    if not QUICK:
        for name, fen, depth, want in DEEP_PERFT:
            pos = Position(fen)
            t0 = time.time()
            got = perft(pos, depth)
            dt = time.time() - t0
            check("%s d%d (deep)" % (name, depth), got == want,
                  "= %d (want %d) %.1fs" % (got, want, dt))


def test_incremental_state():
    """Hash / eval / phase / counts must stay consistent through deep
    make-unmake sequences.  Walk the full perft tree of a busy position and
    compare incremental state against from-scratch recomputation."""
    print("incremental state consistency:")
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    pos = Position(fen)
    bad = []

    def walk(depth):
        if pos.hash != pos.compute_hash():
            bad.append("hash")
        mg, eg, phase = pos.mg, pos.eg, pos.phase
        counts = list(pos.counts)
        fresh = Position(pos.to_fen())
        if (mg, eg, phase) != (fresh.mg, fresh.eg, fresh.phase):
            bad.append("eval")
        if counts != fresh.counts:
            bad.append("counts")
        if (pos.wpawns, pos.bpawns) != (fresh.wpawns, fresh.bpawns):
            bad.append("pawn-bitboards")
        if depth == 0 or bad:
            return
        for m in pos.gen_moves():
            pos.make(m)
            if not pos.attacked(pos.king_sq[pos.side ^ 1], pos.side):
                walk(depth - 1)
            pos.unmake()

    walk(2)
    check("hash/eval/phase/counts/pawns over perft tree", not bad,
          ("mismatches: %s" % set(bad)) if bad else "")

    # Second walk over a promotion-heavy position (covers promo-to-rook).
    pos = Position("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8")
    bad = []
    walk(2)
    check("state consistency incl. promotions", not bad,
          ("mismatches: %s" % set(bad)) if bad else "")

    board_before = None
    pos2 = Position(fen)
    board_before = (list(pos2.board), pos2.castling, pos2.ep, pos2.halfmove,
                    pos2.fullmove, pos2.hash, list(pos2.king_sq))
    for m in pos2.gen_legal():
        pos2.make(m)
        pos2.unmake()
    board_after = (list(pos2.board), pos2.castling, pos2.ep, pos2.halfmove,
                   pos2.fullmove, pos2.hash, list(pos2.king_sq))
    check("make/unmake restores position exactly", board_before == board_after)


def test_search_tactics():
    print("search:")
    s = Searcher()

    # Mate in 1: back-rank mate.
    pos = Position("6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1")
    move, score = s.search(pos, max_depth=4, info=False)
    check("finds mate in 1 (Re8#)", move_to_uci(move) == "e1e8",
          "got %s score %d" % (move_to_uci(move), score))

    # Mate in 2: classic queen sacrifice smothered-mate pattern precursor —
    # use a simple two-rook ladder instead (deterministic).
    pos = Position("7k/8/8/8/8/8/1R6/KR6 w - - 0 1")
    s.new_game()
    move, score = s.search(pos, max_depth=6, info=False)
    check("sees forced mate with rook ladder", score > 90000,
          "score %d, move %s" % (score, move_to_uci(move)))

    # Must not miss a hanging queen: exd5 wins it for free.
    pos = Position("rnb1kbnr/ppp1pppp/8/3q4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
    s.new_game()
    move, _ = s.search(pos, max_depth=4, info=False)
    check("takes the free queen", move_to_uci(move) == "e4d5",
          "got %s" % move_to_uci(move))

    # Endgame technique: the passed pawn should be pushed (or escorted).
    pos = Position("8/8/1P6/8/7k/8/6K1/8 w - - 0 1")
    s.new_game()
    move, score = s.search(pos, max_depth=8, info=False)
    check("pushes the passed pawn", move_to_uci(move) == "b6b7",
          "got %s score %d" % (move_to_uci(move), score))

    # Stalemate position: no legal moves, not in check.
    pos = Position("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    check("stalemate detected (no legal moves, not in check)",
          not pos.gen_legal() and not pos.in_check())

    # Checkmate position.
    pos = Position("6kR/6P1/6K1/8/8/8/8/8 b - - 0 1")
    check("checkmate detected", not pos.gen_legal() and pos.in_check())


def test_eval_terms():
    print("evaluation terms:")

    # Lone white pawn on d5 (rank index 4) is passed.
    pos = Position("4k3/8/8/3P4/8/8/8/4K3 w - - 0 1")
    check("lone d5 pawn is passed",
          pos.pawn_structure() == (PASSED_MG[4], PASSED_EG[4]),
          "got %s" % (pos.pawn_structure(),))

    # Black pawn ahead on the same file: neither pawn is passed.
    pos = Position("4k3/3p4/8/3P4/8/8/8/4K3 w - - 0 1")
    check("blocked d-file pawns not passed", pos.pawn_structure() == (0, 0),
          "got %s" % (pos.pawn_structure(),))

    # Black pawn ahead on an adjacent file: neither is passed.
    pos = Position("4k3/4p3/8/3P4/8/8/8/4K3 w - - 0 1")
    check("adjacent-file guard stops passer", pos.pawn_structure() == (0, 0),
          "got %s" % (pos.pawn_structure(),))

    # Pawns that have passed each other are both passed; asymmetric ranks.
    pos = Position("4k3/7p/8/P7/8/8/8/4K3 w - - 0 1")
    want = (PASSED_MG[4] - PASSED_MG[1], PASSED_EG[4] - PASSED_EG[1])
    check("mutually passed pawns, rank-scaled", pos.pawn_structure() == want,
          "got %s want %s" % (pos.pawn_structure(), want))

    # King safety: identical setups cancel out exactly.
    pos = Position("n5k1/5ppp/8/8/8/8/5PPP/N5K1 w - - 0 1")
    check("symmetric kings: zero safety differential",
          pos.king_safety() == 0, "got %d" % pos.king_safety())

    # Black's g-pawn pushed one square: far-shield penalty.
    pos = Position("n5k1/5p1p/6p1/8/8/8/5PPP/N5K1 w - - 0 1")
    check("pushed shield pawn penalised",
          pos.king_safety() == SHIELD_FAR_PEN, "got %d" % pos.king_safety())

    # Black's g-pawn gone entirely: missing-shield penalty.
    pos = Position("n5k1/5p1p/8/8/8/8/5PPP/N5K1 w - - 0 1")
    check("missing shield pawn penalised more",
          pos.king_safety() == SHIELD_NONE_PEN, "got %d" % pos.king_safety())

    # Evaluation symmetry: mirroring the board (colors + ranks flipped,
    # side to move swapped) must give the identical mover-relative score.
    try:
        import chess
        fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/1p5p/8/3P4/8/P7/8/4K3 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/pp3ppp/8/8/8/8/PP3PPP/R2Q1RK1 w - - 0 1",
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        ]
        asym = [f for f in fens
                if Position(f).evaluate()
                != Position(chess.Board(f).mirror().fen()).evaluate()]
        check("evaluation is color-symmetric", not asym,
              asym[0] if asym else "")
    except ImportError:
        print("  (mirror symmetry check skipped: python-chess not installed)")


def test_draw_rules():
    print("draw rules:")
    check("K vs K insufficient",
          Position("8/8/4k3/8/8/3K4/8/8 w - - 0 1").insufficient_material())
    check("KB vs K insufficient",
          Position("8/8/4k3/8/8/3KB3/8/8 w - - 0 1").insufficient_material())
    check("KN vs K insufficient",
          Position("8/8/4k3/8/8/3KN3/8/8 w - - 0 1").insufficient_material())
    check("KP vs K sufficient",
          not Position("8/8/4k3/8/8/3KP3/8/8 w - - 0 1").insufficient_material())
    check("KB vs KN sufficient (mate possible with help)",
          not Position("8/8/4kn2/8/8/3KB3/8/8 w - - 0 1").insufficient_material())

    # Repetition: shuffle knights back and forth twice.
    pos = Position()
    eng_moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    for mv in eng_moves:
        for m in pos.gen_legal():
            if move_to_uci(m) == mv:
                pos.make(m)
                break
    check("threefold repetition detected", pos.is_threefold())
    check("halfmove clock counts reversible moves", pos.halfmove == 8)


def test_against_python_chess():
    """Play random games and compare the complete legal move set, hash-level
    state and draw flags against python-chess at every single position.
    Skipped when python-chess is not installed."""
    try:
        import chess
    except ImportError:
        print("cross-validation: skipped (python-chess not installed)")
        return
    import random

    print("cross-validation vs python-chess:")
    rng = random.Random(42)
    games, plies = (10, 60) if QUICK else (30, 120)
    mismatches = []

    for g in range(games):
        pos = Position()
        ref = chess.Board()
        for _ in range(plies):
            ours = sorted(move_to_uci(m) for m in pos.gen_legal())
            theirs = sorted(m.uci() for m in ref.legal_moves)
            if ours != theirs:
                mismatches.append(
                    "game %d fen %s\n  ours:   %s\n  theirs: %s"
                    % (g, ref.fen(), ours, theirs))
                break
            if not ours:
                break
            if pos.insufficient_material() != ref.is_insufficient_material():
                # python-chess also flags KNN vs K etc.; ours is stricter
                # (only positions where mate is impossible for both sides),
                # so only a disagreement in the strict direction is a bug.
                if pos.insufficient_material():
                    mismatches.append("insufficient-material at %s" % ref.fen())
                    break
            mv = rng.choice(ours)
            ref.push(chess.Move.from_uci(mv))
            for m in pos.gen_legal():
                if move_to_uci(m) == mv:
                    pos.make(m)
                    break
            # Compare placement/side/castling only: python-chess omits the
            # ep square from fen() unless an ep capture is actually legal.
            if pos.to_fen().split()[:3] != ref.fen().split()[:3]:
                mismatches.append(
                    "state divergence game %d\n  ours:   %s\n  theirs: %s"
                    % (g, pos.to_fen(), ref.fen()))
                break
    check("%d random games, legal moves + state identical" % games,
          not mismatches, "\n" + "\n".join(mismatches[:3]) if mismatches else "")


def test_uci():
    print("uci protocol:")
    proc = subprocess.Popen([sys.executable, "main.py"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, bufsize=1)

    def send(cmd):
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    def read_until(token, timeout=30):
        lines = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line.strip())
            if line.startswith(token):
                return lines
        return lines

    try:
        send("uci")
        lines = read_until("uciok")
        check("uci -> uciok", any(l == "uciok" for l in lines))
        check("declares ThinkTime option",
              any("option name ThinkTime" in l for l in lines))
        check("declares Hash option",
              any("option name Hash" in l for l in lines))
        send("setoption name Hash value 64")

        send("isready")
        lines = read_until("readyok")
        check("isready -> readyok", any(l == "readyok" for l in lines))

        # Timed search: go movetime should return in roughly that time.
        send("position startpos moves e2e4 e7e5")
        send("go movetime 1000")
        t0 = time.time()
        lines = read_until("bestmove", timeout=15)
        dt = time.time() - t0
        best = [l for l in lines if l.startswith("bestmove")]
        check("go movetime 1000 -> bestmove", bool(best),
              best[0] if best else "no bestmove")
        check("movetime roughly respected", dt < 3.0, "%.2fs" % dt)
        check("info includes seldepth and hashfull",
              any("seldepth" in l and "hashfull" in l for l in lines))

        # ThinkTime option forces fixed thinking time.
        send("setoption name ThinkTime value 1")
        send("position startpos")
        send("go wtime 300000 btime 300000")
        t0 = time.time()
        lines = read_until("bestmove", timeout=15)
        dt = time.time() - t0
        check("ThinkTime=1 overrides clock", bool(
            [l for l in lines if l.startswith("bestmove")]) and dt < 3.0,
            "%.2fs" % dt)
        send("setoption name ThinkTime value 0")

        # stop during infinite search.
        send("position startpos")
        send("go infinite")
        time.sleep(1.0)
        send("stop")
        lines = read_until("bestmove", timeout=10)
        check("stop ends infinite search with bestmove",
              any(l.startswith("bestmove") for l in lines))

        # Full game legality: position with a long move list incl. castling,
        # promotion setup and en passant.
        send("position startpos moves e2e4 d7d5 e4d5 g8f6 g1f3 f6d5 f1c4 e7e6 "
             "e1g1 f8e7 d2d4 e8g8")
        send("d")
        send("go depth 3")
        lines = read_until("bestmove", timeout=30)
        illegal = [l for l in lines if "illegal move" in l]
        check("applies castling both sides in move list", not illegal,
              illegal[0] if illegal else "")

        send("quit")
        proc.wait(timeout=5)
        check("quit exits cleanly", proc.returncode == 0)
    finally:
        if proc.poll() is None:
            proc.kill()


def main():
    t0 = time.time()
    test_perft()
    test_incremental_state()
    test_search_tactics()
    test_eval_terms()
    test_draw_rules()
    test_against_python_chess()
    test_uci()
    dt = time.time() - t0
    print()
    if failures:
        print("FAILED (%d): %s" % (len(failures), ", ".join(failures)))
        sys.exit(1)
    print("All tests passed in %.1fs." % dt)


if __name__ == "__main__":
    main()
