#!/usr/bin/env python3
"""Verification suite for the Zimua chess engine.

Run:  python tests.py            (full suite, ~1-3 minutes)
      python tests.py --quick    (skips the deepest perft counts)

The rules/search tests run twice: once with the hand-crafted eval (HCE)
and once with an NNUE network active -- the shipped nnue/zimua.nnue when
present, otherwise a deterministic random test net written to a temp file
(so the NNUE code paths are always exercised).  NNUE-specific tests always
use the random test net.

Syzygy tablebase tests run only when python-chess is importable and
ZIMUA_SYZYGY_TEST_PATH names a directory of Syzygy tables (they need at
least KQvK, KRvK, KBNvK, KRvKB and KPvKP, .rtbw + .rtbz):

      ZIMUA_SYZYGY_TEST_PATH=/path/to/syzygy python tests.py --syzygy
                                 (--syzygy: only the tablebase tests)

Perft compares the number of legal move paths from standard test positions
against published reference counts; a single wrong number means a move
generation / make / unmake bug.
"""

import os
import random
import struct
import subprocess
import sys
import tempfile
import time

import main as engine
from main import (Position, Searcher, perft, move_to_uci, START_FEN,
                  PASSED_MG, PASSED_EG)

QUICK = "--quick" in sys.argv
SYZYGY_ONLY = "--syzygy" in sys.argv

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


def test_perft(max_nodes=None):
    print("perft:")
    for name, fen, expected in PERFT_SUITE:
        pos = Position(fen)
        for depth, want in sorted(expected.items()):
            if max_nodes is not None and want > max_nodes:
                continue
            t0 = time.time()
            got = perft(pos, depth)
            dt = time.time() - t0
            check("%s d%d" % (name, depth), got == want,
                  "= %d (want %d) %.2fs" % (got, want, dt))
    if not QUICK and max_nodes is None:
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


def test_search_tactics(eval_specific=True):
    """eval_specific=False skips checks that need a sensible evaluation
    (used with the random test network)."""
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
    if eval_specific:
        pos = Position("rnb1kbnr/ppp1pppp/8/3q4/4P3/8/PPPP1PPP/RNBQKBNR "
                       "w KQkq - 0 1")
        s.new_game()
        move, _ = s.search(pos, max_depth=4, info=False)
        check("takes the free queen", move_to_uci(move) == "e4d5",
              "got %s" % move_to_uci(move))

    # Endgame technique: the passed pawn should be pushed or escorted.
    # (v1.7's LMR+futility combination prefers the equally-winning Kf3
    # escort at depth 8, with b7/promotion in the PV — accept both, but
    # the score must show the win.)
    if eval_specific:
        pos = Position("8/8/1P6/8/7k/8/6K1/8 w - - 0 1")
        s.new_game()
        move, score = s.search(pos, max_depth=8, info=False)
        # 900 cp is calibrated for the HCE; a net need only see a clear win.
        want = 900 if engine.NETWORK is None else 300
        check("pushes or escorts the passed pawn",
              move_to_uci(move) in ("b6b7", "g2f3") and score > want,
              "got %s score %d" % (move_to_uci(move), score))

    # A search aborted by its node limit mid-iteration must hand the
    # position back unchanged (datagen records pos.to_fen() after search).
    for fen in ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R "
                "w KQkq - 0 1", START_FEN):
        pos = Position(fen)
        s.new_game()
        s.search(pos, node_limit=3000, info=False)
        check("node-limited search restores the position",
              pos.to_fen() == Position(fen).to_fen() and not pos.undo
              and pos.hash == pos.compute_hash()
              and (pos.acc_w, pos.acc_b) == (Position(fen).acc_w,
                                             Position(fen).acc_b),
              pos.to_fen())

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

    # evaluate() inlines the HCE for speed; it must equal evaluate_hce().
    if engine.NETWORK is None:
        diff = [f for f in NN_FENS
                if Position(f).evaluate() != Position(f).evaluate_hce()]
        check("inlined HCE == evaluate_hce()", not diff,
              diff[0] if diff else "")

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

# ---------------------------------------------------------------------------
# Syzygy tablebases
# ---------------------------------------------------------------------------

def engine_move(pos, uci):
    for m in pos.gen_legal():
        if move_to_uci(m) == uci:
            return m
    raise ValueError("no legal move %s in %s" % (uci, pos.to_fen()))


def tb_outcome(ref, board):
    """50-move-aware result for the side to move of a python-chess board:
    2 win, 0 draw (incl. cursed / blessed), -2 loss; plus the raw DTZ."""
    if board.is_checkmate():
        return -2, -1
    dtz = ref.probe_dtz(board)
    if dtz > 0:
        return (2 if dtz + board.halfmove_clock <= 100 else 0), dtz
    if dtz < 0:
        return (-2 if -dtz + board.halfmove_clock <= 100 else 0), dtz
    return 0, 0


def tb_best_move(ref, board):
    """python-chess's tablebase-perfect move: the best 50-move-aware
    result, then (winning) the fastest or (not winning) the slowest
    progress for the opponent."""
    best = None
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            key = (-3, 0)
        else:
            v, dtz = tb_outcome(ref, board)
            key = (v, -dtz)   # opponent's view: lower is better for us
        board.pop()
        if best is None or key < best[0]:
            best = (key, move)
    return best[1]


def tb_playout(searcher, ref, fen, max_plies=200, depth=4, check=None):
    """Zimua (the side to move in `fen`) against python-chess's
    tablebase-perfect play.  Returns (result string, plies)."""
    import chess
    board = chess.Board(fen)
    pos = Position(fen)
    zimua = board.turn
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        if board.turn == zimua:
            m, _ = searcher.search(pos, max_depth=depth, info=False)
            uci = move_to_uci(m)
        else:
            uci = tb_best_move(ref, board).uci()
        board.push_uci(uci)
        pos.make(engine_move(pos, uci))
        plies += 1
        if check is not None and board.turn != zimua \
                and not board.is_game_over():
            check(board)
    return board.result(claim_draw=True), plies


SYZYGY_NEEDED = ("KQvK", "KRvK", "KBNvK", "KRvKB", "KPvKP")


def test_syzygy():
    print("syzygy tablebases:")
    path = os.environ.get("ZIMUA_SYZYGY_TEST_PATH", "")
    if not path:
        print("  (skipped: set ZIMUA_SYZYGY_TEST_PATH to a directory with "
              "Syzygy tables to run these tests)")
        return
    module, err = engine.import_chess_syzygy()
    if module is None:
        print("  (skipped: %s)" % err)
        return
    missing = [t for t in SYZYGY_NEEDED for ext in (".rtbw", ".rtbz")
               if not any(os.path.isfile(os.path.join(d, t + ext))
                          for d in path.split(os.pathsep))]
    if missing:
        print("  (skipped: tables missing from ZIMUA_SYZYGY_TEST_PATH: %s)"
              % ", ".join(sorted(set(missing))))
        return
    import chess
    tb = engine.Syzygy(path, module)
    ref = module.open_tablebase(path.split(os.pathsep)[0])
    for d in path.split(os.pathsep)[1:]:
        ref.add_directory(d)
    TB_WIN = engine.TB_WIN
    INF = engine.INF
    check("opens the tables", tb.wdl_count >= 5 and tb.max_pieces >= 4,
          tb.describe())
    check("bitboard Board conversion verified", tb.fast_board)
    for fen in ("8/8/2k5/8/2Pp4/8/3R4/2K5 b - c3 0 1",
                "8/8/8/8/8/2k5/8/K2Q4 w - - 13 40"):
        b = tb.board(Position(fen))
        ref_b = chess.Board(fen)
        check("Board conversion %s" % fen, b.fen() == ref_b.fen()
              and b.ep_square == ref_b.ep_square and b.is_valid(), b.fen())

    # Root: won positions are converted against perfect defence within
    # the 50-move rule (DTZ play, no search needed).
    s = Searcher()
    s.set_tablebase(tb)
    wins = [
        ("KQvK", "8/8/8/4k3/8/8/8/KQ6 w - - 0 1"),
        ("KQvK", "8/8/8/8/3K4/8/8/6qk b - - 0 1"),
        ("KQvK", "1k6/8/8/8/8/8/6Q1/7K w - - 0 1"),
        ("KRvK", "8/8/8/3k4/8/8/8/R6K w - - 0 1"),
        ("KRvK", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"),
        ("KRvK", "8/8/8/8/2K5/8/2k5/7r b - - 0 1"),
        ("KBNvK", "8/8/8/4k3/8/8/8/KBN5 w - - 0 1"),
        ("KBNvK", "k7/8/8/8/8/8/8/4KBN1 w - - 0 1"),
        ("KBNvK", "8/8/3k4/8/8/2NB4/8/6K1 w - - 0 1"),
    ]
    for name, fen in wins:
        t0 = time.time()
        res, plies = tb_playout(s, ref, fen)
        want = "1-0" if " w " in fen else "0-1"
        check("%s win converted: %s" % (name, fen), res == want,
              "%s in %d plies, %.1fs" % (res, plies, time.time() - t0))

    # A won root position is played straight from the tables.
    pos = Position("8/8/8/4k3/8/8/8/KQ6 w - - 0 1")
    m, score = s.search(pos, max_depth=20, info=False)
    check("root TB win: no search, TB score",
          s.nodes == 0 and TB_WIN - 100 < score <= TB_WIN,
          "%s score %d nodes %d" % (move_to_uci(m), score, s.nodes))
    pos = Position("7k/8/6K1/8/8/8/8/Q7 w - - 0 1")
    m, score = s.search(pos, max_depth=20, info=False)
    check("root TB win: mate in one played", move_to_uci(m) == "a1a8"
          and score == engine.MATE - 1, "%s %d" % (move_to_uci(m), score))
    # Lost root: longest resistance, TB loss score.
    pos = Position("8/8/8/4k3/8/8/8/KQ6 b - - 0 1")
    m, score = s.search(pos, max_depth=3, info=False)
    check("root TB loss: TB loss score", -TB_WIN <= score < -TB_WIN + 100,
          "%s %d" % (move_to_uci(m), score))
    # 50-move rule: a KBNvK win that needs more plies than the clock
    # leaves is a draw ("cursed win") and must be scored as one.
    fen = "8/8/8/4k3/8/8/8/KBN5 w - - %d 60"
    dtz = ref.probe_dtz(chess.Board(fen % 0))
    pos = Position(fen % (100 - dtz + 6))
    m, score = s.search(pos, max_depth=3, info=False)
    check("root cursed win scored as a draw", score == 0 and s.nodes > 0,
          "dtz %d, halfmove %d: %s %d" % (dtz, 100 - dtz + 6,
                                           move_to_uci(m), score))

    # Drawn positions: Zimua never lets python-chess's perfect play win.
    def no_win_for_opponent(board, label):
        def f(b):
            v, dtz = tb_outcome(ref, b)
            if v == 2:
                failures_here.append("%s (dtz %d)" % (b.fen(), dtz))
        return f
    draws = [
        ("KRvKB defending", "8/8/3k4/8/1b6/4K3/8/7R b - - 0 1"),
        ("KRvKB defending", "8/8/8/8/2k5/4b3/2K5/7R b - - 0 1"),
        ("KRvKB attacking", "8/8/4k3/8/8/2b1K3/8/4R3 w - - 0 1"),
        ("KPvKP", "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"),
        ("KPvKP", "8/5k2/8/2p5/2P5/8/5K2/8 b - - 0 1"),
    ]
    for name, fen in draws:
        b0 = chess.Board(fen)
        assert ref.probe_wdl(b0) == 0, fen
        failures_here = []
        t0 = time.time()
        res, plies = tb_playout(s, ref, fen, max_plies=30, depth=3,
                                check=no_win_for_opponent(b0, name))
        check("%s holds the draw: %s" % (name, fen), not failures_here,
              "%d plies, %.1fs %s" % (plies, time.time() - t0,
                                      failures_here[:1]))
    pos = Position("8/8/4k3/8/8/2b1K3/8/4R3 w - - 0 1")
    m, score = s.search(pos, max_depth=4, info=False)
    check("root TB draw: score 0", score == 0, "%s %d" % (move_to_uci(m),
                                                          score))
    # The root keeps the best WDL even when the DTZ probe fails (with the
    # test set, g8=Q needs the missing KQvKB table): ranking by WDL alone.
    fen = "8/6P1/8/8/k7/3K3b/8/8 b - - 0 1"
    pos = Position(fen)
    ranked = s.tb_root_probe(pos, pos.gen_legal())
    m, score = s.search(Position(fen), max_depth=4, info=False)
    b0 = chess.Board(fen)
    b0.push_uci(move_to_uci(m))
    check("root keeps the draw (WDL-only ranking if DTZ fails)",
          ranked is not None and ranked[0] == 0 and score == 0
          and ref.probe_wdl(b0) == 0,
          "%s %d, dtz used: %s" % (move_to_uci(m), score,
                                   ranked and ranked[2]))

    # In-search WDL probes (non-root nodes with a fresh 50-move counter).
    s2 = Searcher()
    s2.set_tablebase(tb)
    for fen, want in (("8/8/8/4k3/8/8/8/KQ6 w - - 0 1", TB_WIN - 1),
                      ("8/8/8/4k3/8/8/8/KQ6 b - - 0 1", 1 - TB_WIN),
                      ("8/8/4k3/8/8/2b1K3/8/4R3 w - - 0 1", 0),
                      ("8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1", 0)):
        s2.tt.clear()
        got = s2.negamax(Position(fen), 2, -INF, INF, 1, True)
        check("in-search WDL score %s" % fen, got == want,
              "got %d want %d" % (got, want))
    s2.tt.clear()
    got = s2.negamax(Position("8/8/8/4k3/8/8/8/KQ6 w - - 7 1"), 2, -INF, INF,
                     1, True)
    check("no in-search probe with a running 50-move counter",
          abs(got) < 20000, "got %d" % got)
    s2.set_tablebase(tb, probe_depth=5)
    s2.tt.clear()
    got = s2.negamax(Position("8/8/8/4k3/8/8/8/KQ6 w - - 0 1"), 2, -INF, INF,
                     1, True)
    check("SyzygyProbeDepth respected", abs(got) < 20000, "got %d" % got)
    # A capture into a won table from outside the probe limit.
    s3 = Searcher()
    s3.set_tablebase(tb, probe_limit=4)
    pos = Position("3r3k/p7/8/8/8/8/8/3Q2K1 w - - 0 1")
    m, score = s3.search(pos, max_depth=3, info=False)
    check("search converts into a won table (Qxd8+, KQvKP)",
          move_to_uci(m) == "d1d8" and score >= TB_WIN - engine.MAX_PLY
          and s3.tb_hits > 0,
          "%s %d tbhits %d" % (move_to_uci(m), score, s3.tb_hits))

    # A checkmating capture is reported as mate, not as a TB win.
    s4 = Searcher()
    s4.set_tablebase(tb, probe_limit=3)   # root (4 men) out of range
    m, score = s4.search(Position("1b5k/8/6K1/8/8/8/8/1R6 w - - 0 1"),
                         max_depth=3, info=False)
    check("in-search probe keeps mate scores (Rxb8#)",
          move_to_uci(m) == "b1b8" and score == engine.MATE - 1,
          "%s %d" % (move_to_uci(m), score))
    # TB scores are stored node-relative in the TT (like mate scores).
    s4.set_tablebase(tb)
    s4.tt.clear()
    p4 = Position("8/8/8/4k3/8/8/8/KQ6 w - - 0 1")
    s4.negamax(p4, 2, -INF, INF, 1, True)
    stored = s4.tt[p4.hash][2]
    got = s4.negamax(p4, 2, -INF, INF, 3, True)
    check("TB score stored ply-relative in the TT",
          stored == TB_WIN and got == TB_WIN - 3,
          "stored %d, read at ply 3 %d" % (stored, got))
    # A zeroing win at halfmove 99 is a real win (the capture resets the
    # clock), not a cursed win.
    fen = "8/8/8/3k4/8/8/1b6/KR6 w - - 99 80"
    pos = Position(fen)
    ranked = s4.tb_root_probe(pos, pos.gen_legal())
    m, score = s4.search(Position(fen), max_depth=3, info=False)
    check("zeroing win at halfmove 99 counts as a win",
          ranked is not None and ranked[0] == 2
          and score >= TB_WIN - engine.MAX_PLY
          and move_to_uci(m) in ("a1b2", "b1b2"),
          "%s %d class %s" % (move_to_uci(m), score, ranked and ranked[0]))
    # A truncated table file: the probe is ignored, the search still
    # finishes from the right position.
    with tempfile.TemporaryDirectory() as bad:
        with open(os.path.join(bad, "KRvK.rtbw"), "wb") as f:
            with open(os.path.join(path.split(os.pathsep)[0],
                                   "KRvK.rtbw"), "rb") as g:
                f.write(g.read(100))
        btb = engine.Syzygy(bad, module)
        s5 = Searcher()
        s5.set_tablebase(btb)
        fen = "8/8/8/4k3/8/3p4/8/3RK3 w - - 0 1"
        pos = Position(fen)
        legal = pos.gen_legal()
        try:
            m, _ = s5.search(pos, max_depth=4, info=False)
            ok, detail = m in legal and pos.to_fen() == fen, move_to_uci(m)
        except Exception as exc:
            ok, detail = False, "raised %r" % exc
        btb.close()
    check("corrupt table file: probe ignored, no crash", ok, detail)

    # Tablebases off (or nothing in range): the search is unchanged.
    for fen, depth in ((START_FEN, 4),
                       ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/"
                        "R3K2R w KQkq - 0 1", 3),
                       ("8/8/4k3/8/2R5/4K3/4P3/4r3 w - - 0 50", 5)):
        fresh = Searcher()
        r0 = fresh.search(Position(fen), max_depth=depth, info=False)
        n0 = fresh.nodes
        toggled = Searcher()
        toggled.set_tablebase(tb)
        toggled.set_tablebase(None)
        r1 = toggled.search(Position(fen), max_depth=depth, info=False)
        check("TB off: identical search %s" % fen[:20],
              r0 == r1 and n0 == toggled.nodes and toggled.tb_hits == 0,
              "%s/%d vs %s/%d" % (r0, n0, r1, toggled.nodes))
    for fen, depth in ((START_FEN, 4),):
        fresh = Searcher()
        r0 = fresh.search(Position(fen), max_depth=depth, info=False)
        on = Searcher()
        on.set_tablebase(tb)
        r1 = on.search(Position(fen), max_depth=depth, info=False)
        check("TB on, nothing in range: identical search",
              r0 == r1 and fresh.nodes == on.nodes, "%s vs %s" % (r0, r1))
    ref.close()
    tb.close()

    # UCI options.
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
        for opt in ("SyzygyPath", "SyzygyProbeLimit", "SyzygyProbeDepth"):
            check("declares %s option" % opt,
                  any(l.startswith("option name %s " % opt) for l in lines))
        send("setoption name SyzygyPath value /nonexistent/zimua-syzygy")
        send("isready")
        lines = read_until("readyok")
        check("bad SyzygyPath -> info string, no crash",
              any("Syzygy: off" in l and "unusable" in l for l in lines),
              " | ".join(lines))
        send("position fen 8/8/8/4k3/8/8/8/KQ6 w - - 0 1")
        send("go depth 3")
        lines = read_until("bestmove")
        check("bad SyzygyPath: still searches",
              any(l.startswith("bestmove") for l in lines)
              and not any("tbhits" in l for l in lines))
        send("setoption name SyzygyPath value %s" % path)
        send("setoption name SyzygyProbeLimit value 4")
        send("isready")
        lines = read_until("readyok")
        check("good SyzygyPath -> info string with table counts",
              any("WDL" in l and "DTZ" in l and "<= 4 pieces" in l
                  for l in lines), " | ".join(lines))
        send("go depth 10")
        lines = read_until("bestmove")
        info = [l for l in lines if l.startswith("info depth")]
        check("TB win at root: info line with TB score and tbhits",
              bool(info) and " tbhits " in info[-1]
              and int(info[-1].split(" score cp ")[1].split()[0])
              > TB_WIN - 100, info[-1] if info else " | ".join(lines))
        send("setoption name SyzygyPath value <empty>")
        send("isready")
        lines = read_until("readyok")
        check("empty SyzygyPath switches probing off",
              any("Syzygy: off" in l for l in lines))
        send("go depth 3")
        lines = read_until("bestmove")
        check("probing off: no tbhits in info",
              not any("tbhits" in l for l in lines))
        send("quit")
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()


# ---------------------------------------------------------------------------
# NNUE
# ---------------------------------------------------------------------------

TEST_NET_H = 16


def write_test_net(path, hidden=TEST_NET_H, seed=2026, buckets=None):
    """Deterministic test network (format per main.py / train.py): ZNN1
    when `buckets` is None, else ZNN2 with that many output buckets.

    Neurons 0-3 count the perspective's own material (out weights +127 for
    'us', -127 for 'them': roughly 75 cp per pawn), the rest are small
    random noise -- so searches behave like a weak real eval instead of
    exploding on pure noise, while every weight path is still exercised.
    The ZNN1 net (and bucket 0 of a ZNN2 net with the same seed) is
    byte-for-byte what earlier versions of this generator wrote.  Further
    buckets get their own noise weights, a different material weight and
    a different bias, so each bucket evaluates distinctly."""
    rng = random.Random(seed)
    val = (6, 18, 18, 30, 54, 0)
    ft = []
    for f in range(768):
        rel, pt = divmod(f // 64, 6)
        for j in range(hidden):
            ft.append((val[pt] if rel == 0 else 0) if j < 4
                      else rng.randint(-8, 8))
    ftb = [0 if j < 4 else rng.randint(0, 128) for j in range(hidden)]
    out_us = [127 if j < 4 else rng.randint(-4, 4) for j in range(hidden)]
    out_them = [-127 if j < 4 else rng.randint(-4, 4)
                for j in range(hidden)]
    bias = rng.randint(-300, 300)
    outs = [(out_us, out_them, bias)]
    for b in range(1, buckets or 1):
        mat = 127 - 9 * b
        outs.append(([mat if j < 4 else rng.randint(-6, 6)
                      for j in range(hidden)],
                     [-mat if j < 4 else rng.randint(-6, 6)
                      for j in range(hidden)],
                     rng.randint(-3000, 3000)))
    with open(path, "wb") as f:
        if buckets is None:
            f.write(b"ZNN1" + struct.pack("<i", hidden))
        else:
            f.write(b"ZNN2" + struct.pack("<ii", hidden, buckets))
        f.write(struct.pack("<%dh" % len(ft), *ft))
        f.write(struct.pack("<%dh" % hidden, *ftb))
        for o_us, o_them, _ in outs:
            f.write(struct.pack("<%dh" % (2 * hidden), *(o_us + o_them)))
        f.write(struct.pack("<%di" % len(outs), *[o[2] for o in outs]))


def king_bucket_layout(n):
    """(mirror, table[64]) of the predefined --king-buckets layouts (see
    nnue/README.md), written out independently of train.py."""
    def half(sq):           # sq on files a-d
        f, r = sq & 7, sq >> 3
        if n == 1:
            return 0
        if n == 4:
            return (0 if f < 2 else 1) if r == 0 else (2 if r == 1 else 3)
        if n == 8:
            if r == 0:
                return f
            if r == 1:
                return 4 if f < 2 else 5
            return 6 if r < 4 else 7
        if n == 16:
            if r < 2:
                return r * 4 + f
            if r < 4:
                return 8 + 2 * (r - 2) + (f >= 2)
            return (12 if r < 6 else 14) + (f >= 2)
        if n == 32:
            return r * 4 + f
        raise ValueError(n)
    return (1 if n > 1 else 0), [half(sq if sq & 7 < 4 else sq ^ 7)
                                 for sq in range(64)]


def write_test_net3(path, hidden=TEST_NET_H, buckets=8, kbuckets=4,
                    seed=303, mirror=None, table=None):
    """Deterministic ZNN3 test network: like write_test_net (material
    neurons 0-3) but every king bucket has its own noise rows and its own
    material weights, so a wrong king bucket or a missed mirror changes
    the eval."""
    rng = random.Random(seed)
    if table is None:
        lay_mirror, table = king_bucket_layout(kbuckets)
        if mirror is None:
            mirror = lay_mirror
    val = (6, 18, 18, 30, 54, 0)
    ft = []
    for kb in range(kbuckets):
        for f in range(768):
            rel, pt = divmod(f // 64, 6)
            for j in range(hidden):
                ft.append((val[pt] + (kb % 5) if rel == 0 else kb % 3)
                          if j < 4 else rng.randint(-9, 9))
    ftb = [0 if j < 4 else rng.randint(0, 128) for j in range(hidden)]
    with open(path, "wb") as f:
        f.write(b"ZNN3" + struct.pack("<iii", hidden, buckets, kbuckets)
                + bytes([mirror]) + bytes(table))
        f.write(struct.pack("<%dh" % len(ft), *ft))
        f.write(struct.pack("<%dh" % hidden, *ftb))
        for b in range(buckets):
            mat = 127 - 9 * b
            f.write(struct.pack("<%dh" % (2 * hidden),
                                *([mat if j < 4 else rng.randint(-5, 5)
                                   for j in range(hidden)] +
                                  [-mat if j < 4 else rng.randint(-5, 5)
                                   for j in range(hidden)])))
        f.write(struct.pack("<%di" % buckets,
                            *[rng.randint(-2000, 2000)
                              for _ in range(buckets)]))


def flip_files_fen(fen):
    """Mirror the board left-right (a<->h).  Castling rights are dropped
    (they do not affect the eval); the en passant file is flipped."""
    parts = fen.split()
    board = "/".join(row[::-1] for row in
                     ("".join("1" * int(c) if c.isdigit() else c
                              for c in r) for r in parts[0].split("/")))
    ep = parts[3]
    if ep != "-":
        ep = "hgfedcba"["abcdefgh".index(ep[0])] + ep[1]
    return " ".join([board, parts[1], "-", ep] + parts[4:])


def mirror_fen(fen):
    """Swap colors and flip the board vertically (python-chess mirror())."""
    parts = fen.split()
    board = "/".join(reversed(parts[0].split("/"))).swapcase()
    side = "b" if parts[1] == "w" else "w"
    castle = parts[2]
    if castle != "-":
        castle = "".join(sorted(castle.swapcase(),
                                key=lambda c: "KQkq".index(c)))
    ep = parts[3]
    if ep != "-":
        ep = ep[0] + ("6" if ep[1] == "3" else "3")
    return " ".join([board, side, castle, ep] + parts[4:])


def reference_nn_eval(net, fen):
    """Straight-from-the-contract NN eval, independent of the incremental
    code and of main.py's row tables."""
    hidden = net.hidden
    acc = {0: list(net.ft_bias), 1: list(net.ft_bias)}
    rows = fen.split()[0].split("/")
    # King state of each perspective (ZNN3; KB=1 nets: bucket 0, no
    # mirror): own king square in relative coordinates -> (base, xor).
    kings = {}
    for r, row in enumerate(rows):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
                continue
            if ch in "Kk":
                kings[ch == "K"] = (7 - r) * 8 + f
            f += 1
    table = getattr(net, "kb_table", (0,) * 64)
    mirror = getattr(net, "mirror", 0)
    state = {}
    for persp, white in ((0, True), (1, False)):
        ksq = kings.get(white, 0) ^ (0 if white else 56)
        x = 7 if mirror and ksq % 8 >= 4 else 0
        state[persp] = (table[ksq ^ x] * 768, x)
    npieces = sum(ch.isalpha() for ch in fen.split()[0])
    bucket = min(max((npieces - 2) // 4, 0), net.buckets - 1)
    out_us, out_them, out_bias = net.outs[bucket]
    for r, row in enumerate(rows):
        rank = 7 - r
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
                continue
            pt = "pnbrqk".index(ch.lower())
            white = ch.isupper()
            sq = rank * 8 + f
            fw = state[0][0] + ((0 if white else 1) * 6 + pt) * 64 \
                + (sq ^ state[0][1])
            fb = state[1][0] + ((1 if white else 0) * 6 + pt) * 64 \
                + (sq ^ 56 ^ state[1][1])
            for j in range(hidden):
                acc[0][j] += net.ft_rows[fw][j]
                acc[1][j] += net.ft_rows[fb][j]
            f += 1
    us, them = (acc[0], acc[1]) if fen.split()[1] == "w" else \
        (acc[1], acc[0])
    s = out_bias
    for j in range(hidden):
        s += min(max(us[j], 0), 255) * out_us[j]
        s += min(max(them[j], 0), 255) * out_them[j]
    v = abs(s) * 400 // (255 * 64)
    v = v if s >= 0 else -v
    return max(-20000, min(20000, v))


NN_FENS = [
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    # capture-promotions for both colors
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",
    # en passant available for both sides' structures
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq d3 0 3",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]

# Sparse positions so every output bucket of a B=8 net is reached
# (piece counts 2, 3, 5, 6, 10, 16, 20, 25 -> buckets 0,0,0,1,2,3,4,5;
# the full-board NN_FENS add buckets 6-7).
NN_FENS_SPARSE = [
    "8/8/8/4k3/8/8/8/4K3 w - - 0 1",
    "8/8/8/4k3/8/8/3Q4/4K3 b - - 0 1",
    "8/5p2/8/4k3/8/2P5/3Q4/4K3 w - - 0 1",
    "8/5p2/8/4k3/3n4/2P5/3Q4/4K3 b - - 0 1",
    "8/1p3p2/2r5/4k3/3n4/2P5/1P1Q4/4K1N1 w - - 0 1",
    "r7/1p3pp1/2r5/p3k3/3n2P1/1PP2N2/1P1Q4/4K2R b - - 0 1",
    "r2q4/1p1b1pp1/2r5/p3k3/3n2P1/1PP4N/1P1QB3/R3K2R w KQ - 0 1",
    "r2q1r2/1p1b1ppk/2n1p3/p3P3/3n2P1/1PPB1N2/1P1QBP2/R3K2R b KQ - 0 1",
]

# Evaluations of NN_FENS by the ZNN1 test net (write_test_net defaults) as
# computed by the engine before output buckets existed: ZNN1 support must
# not change a single value.
ZNN1_REGRESSION_EVALS = [16, 18, 22, 27, 20, 13, 13, 29]
# Evaluations of NN_FENS + NN_FENS_SPARSE by the ZNN2 test net
# (write_test_net(buckets=8)) as computed by the engine before king
# buckets (ZNN3) existed.
ZNN2_REGRESSION_EVALS = [-6, 11, 58, 42, 47, -8, -8, 51,
                         22, -645, 695, -396, 302, -159, -58, -184]


def check_rejected(label, blob):
    bad_dir = tempfile.mkdtemp(prefix="zimua-nn-")
    bp = os.path.join(bad_dir, "bad.nnue")
    try:
        with open(bp, "wb") as f:
            f.write(blob)
        try:
            engine.load_network(bp)
            ok = False
        except ValueError:
            ok = True
        check("rejects %s" % label, ok)
    finally:
        os.remove(bp)
        os.rmdir(bad_dir)


def test_nnue_loader(path, path2):
    print("nnue loader:")
    net = engine.load_network(path)
    check("loads ZNN1 test net as B=1", net.hidden == TEST_NET_H and
          net.buckets == 1 and len(net.ft_rows) == 768 and
          len(net.out_us) == TEST_NET_H and len(net.outs) == 1)
    with open(path, "rb") as f:
        data = f.read()
    for label, blob in (("bad magic", b"ZNN0" + data[4:]),
                        ("truncated", data[:-1]),
                        ("trailing byte", data + b"\0"),
                        ("wrong H", data[:4] + struct.pack("<i", 17)
                         + data[8:]),
                        ("ZNN1 payload under ZNN2 magic",
                         b"ZNN2" + data[4:])):
        check_rejected(label, blob)

    net2 = engine.load_network(path2)
    check("loads ZNN2 test net (H=%d, B=8)" % TEST_NET_H,
          net2.hidden == TEST_NET_H and net2.buckets == 8 and
          len(net2.outs) == 8 and
          all(len(o[0]) == len(o[1]) == TEST_NET_H for o in net2.outs) and
          len(set(o[2] for o in net2.outs)) == 8)
    check("ZNN2 shares FT and bucket 0 with the same-seed ZNN1 net",
          net2.ft_rows == net.ft_rows and net2.ft_bias == net.ft_bias and
          net2.outs[0] == net.outs[0])
    with open(path2, "rb") as f:
        data2 = f.read()
    hb = struct.pack("<i", TEST_NET_H)
    for label, blob in (("ZNN2 truncated", data2[:-1]),
                        ("ZNN2 trailing byte", data2 + b"\0"),
                        ("ZNN2 header only", data2[:12]),
                        ("ZNN2 without bucket count", data2[:8]),
                        ("ZNN2 B=0", data2[:4] + hb + struct.pack("<i", 0)
                         + data2[12:]),
                        ("ZNN2 B=65", data2[:4] + hb + struct.pack("<i", 65)
                         + data2[12:]),
                        ("ZNN2 B=-1", data2[:4] + hb
                         + struct.pack("<i", -1) + data2[12:]),
                        ("ZNN2 wrong B", data2[:4] + hb
                         + struct.pack("<i", 7) + data2[12:]),
                        ("ZNN2 wrong H", data2[:4] + struct.pack("<i", 17)
                         + data2[8:])):
        check_rejected(label, blob)

    # ZNN1 nets evaluate exactly as before buckets existed, and a ZNN2 net
    # whose buckets all repeat the ZNN1 output layer evaluates the same.
    engine.set_network(net)
    got = [Position(f).evaluate() for f in NN_FENS]
    check("ZNN1 evals unchanged (regression values)",
          got == ZNN1_REGRESSION_EVALS, "got %s" % got)
    fens = NN_FENS + NN_FENS_SPARSE
    want = [Position(f).evaluate() for f in fens]
    engine.set_network(net2)
    got = [Position(f).evaluate() for f in fens]
    check("ZNN2 evals unchanged (regression values)",
          got == ZNN2_REGRESSION_EVALS, "got %s" % got)
    hdr_len = 8 + 2 * 769 * TEST_NET_H
    same_dir = tempfile.mkdtemp(prefix="zimua-nn-")
    same = os.path.join(same_dir, "same.nnue")
    try:
        for nb in (1, 8, 64):
            with open(same, "wb") as f:
                f.write(b"ZNN2" + struct.pack("<ii", TEST_NET_H, nb))
                f.write(data[8:hdr_len] + data[hdr_len:-4] * nb
                        + data[-4:] * nb)
            engine.set_network(engine.load_network(same))
            got = [Position(f).evaluate() for f in fens]
            check("ZNN2 B=%d with identical buckets == ZNN1" % nb,
                  got == want, "got %s want %s" % (got, want))
    finally:
        os.remove(same)
        os.rmdir(same_dir)
    engine.set_network(net)


def recount_pieces(pos):
    return sum(1 for sq in engine.VALID_SQUARES if pos.board[sq])


def test_piece_count():
    """Position.npieces (selects the output bucket) must equal a recount
    after every make / unmake / null move, whatever the evaluator."""
    print("piece count (output bucket selector):")
    bad = []
    rng = random.Random(31)
    seen = set()
    games = 20 if QUICK else 80
    for g in range(games):
        pos = Position(rng.choice([START_FEN] + NN_FENS + NN_FENS_SPARSE))
        if pos.npieces != recount_pieces(pos):
            bad.append("set_fen " + pos.to_fen())
            break
        history = []
        for ply in range(150):
            legal = pos.gen_legal()
            if not legal:
                break
            if not pos.in_check() and rng.random() < 0.1:
                pos.make_null()
                history.append(None)
                seen.add("null")
            else:
                caps = [x for x in legal if pos.board[(x >> 7) & 127]
                        or x >> 17 == engine.FLAG_EP]
                special = [x for x in legal if x >> 14]
                r = rng.random()
                m = rng.choice(special if special and r < 0.4 else
                               caps if caps and r < 0.7 else legal)
                if (m >> 14) & 7:
                    seen.add("capture-promo" if pos.board[(m >> 7) & 127]
                             else "promo")
                elif pos.board[(m >> 7) & 127]:
                    seen.add("capture")
                if m >> 17 == engine.FLAG_EP:
                    seen.add("ep")
                if m >> 17 == engine.FLAG_CASTLE:
                    seen.add("castle")
                pos.make(m)
                history.append(m)
            history.append(pos.npieces)
            if pos.npieces != recount_pieces(pos):
                bad.append("make %s" % pos.to_fen())
                break
        while history and not bad:
            history.pop()
            m = history.pop()
            if m is None:
                pos.unmake_null()
            else:
                pos.unmake()
            if pos.npieces != recount_pieces(pos) or \
                    (history and pos.npieces != history[-1]):
                bad.append("unmake " + pos.to_fen())
        if bad:
            break
    check("%d random playouts: npieces == recount after make/unmake"
          % games, not bad, bad[0] if bad else "")
    check("playouts covered captures, ep, promotions, capture-promotions, "
          "castling, null moves",
          seen >= {"capture", "ep", "promo", "capture-promo", "castle",
                   "null"}, str(sorted(seen)))
    # A search leaves it untouched.
    pos = Position(NN_FENS[1])
    n = pos.npieces
    Searcher().search(pos, max_depth=3, info=False)
    check("search restores npieces",
          pos.npieces == n == recount_pieces(pos))
    check("bucket formula (B=8: 2->0, 5->0, 6->1, 32->7; clamps)",
          [engine.nnue_bucket(n, 8) for n in (0, 2, 5, 6, 9, 30, 32, 40)]
          == [0, 0, 0, 1, 1, 7, 7, 7] and
          [engine.nnue_bucket(n, 3) for n in (2, 9, 10, 32)]
          == [0, 1, 2, 2] and engine.nnue_bucket(32, 1) == 0)


def test_nnue_incremental(net):
    """Accumulators after every make / unmake / null move must equal a
    from-scratch rebuild; evaluation must match the contract reference."""
    print("nnue incremental accumulators (H=%d, B=%d%s):"
          % (net.hidden, net.buckets, ", KB=%d" % net.king_buckets
             if net.king_buckets > 1 else ""))
    engine.set_network(net)
    bad = []

    def fresh_accs(pos):
        f = Position(pos.to_fen())
        return f.acc_w, f.acc_b

    def walk(pos, depth):
        accs = pos.nnue_fill()
        if accs != fresh_accs(pos):
            bad.append("make " + pos.to_fen())
            return
        if depth == 0:
            return
        for m in pos.gen_moves():
            pos.make(m)
            if not pos.attacked(pos.king_sq[pos.side ^ 1], pos.side):
                walk(pos, depth - 1)
            pos.unmake()
            if pos.nnue_fill() != accs:
                bad.append("unmake " + pos.to_fen())
                return
        if not pos.in_check():
            pos.make_null()
            if pos.nnue_fill() != fresh_accs(pos):
                bad.append("null " + pos.to_fen())
            pos.unmake_null()
            if pos.nnue_fill() != accs:
                bad.append("unmake_null " + pos.to_fen())

    for fen in NN_FENS:
        walk(Position(fen), 2)
    check("perft-tree walks (castling, ep, promotions, null moves)",
          not bad, bad[0] if bad else "")

    # Random playouts with interleaved null moves, then unwind everything.
    rng = random.Random(7)
    bad = []
    flags = set()
    games = 8 if QUICK else 30
    for g in range(games):
        pos = Position()
        history = []
        for ply in range(200):
            legal = pos.gen_legal()
            if not legal:
                break
            if not pos.in_check() and rng.random() < 0.1:
                pos.make_null()
                history.append(None)
            else:
                # Favour special moves so castling / ep / promotions occur.
                special = [x for x in legal if x >> 14]
                m = rng.choice(special if special and rng.random() < 0.5
                               else legal)
                flags.add(m >> 17)
                if (m >> 14) & 7 and pos.board[(m >> 7) & 127]:
                    flags.add("capture-promo")
                pos.make(m)
                history.append(m)
            history.append(pos.nnue_fill())
            if pos.nnue_fill() != fresh_accs(pos):
                bad.append(pos.to_fen())
                break
            if ply % 7 == 0 and \
                    pos.evaluate() != reference_nn_eval(net, pos.to_fen()):
                bad.append("eval " + pos.to_fen())
                break
        # unwind back to the start, checking each restored state
        while history and not bad:
            history.pop()
            m = history.pop()
            if m is None:
                pos.unmake_null()
            else:
                pos.unmake()
            if pos.nnue_fill() != fresh_accs(pos):
                bad.append("unwind " + pos.to_fen())
    check("%d random playouts with null moves, unwound" % games, not bad,
          bad[0] if bad else "")
    check("playouts covered castling, en passant, capture-promotions",
          engine.FLAG_CASTLE in flags and engine.FLAG_EP in flags
          and "capture-promo" in flags,
          str(sorted(map(str, flags))))

    # Switching networks on a position with history rewrites the history,
    # so unmaking past the switch stays consistent (HCE <-> net, and nets
    # of different hidden size).
    other_dir = tempfile.mkdtemp(prefix="zimua-nn2-")
    other_path = os.path.join(other_dir, "h8.nnue")
    write_test_net(other_path, hidden=8, seed=7)
    other = engine.load_network(other_path)
    write_test_net(other_path, hidden=8, seed=8, buckets=8)
    other_b = engine.load_network(other_path)
    os.remove(other_path)
    os.rmdir(other_dir)
    rng = random.Random(5)
    bad = []
    for _ in range(6):
        engine.set_network(net)
        pos = Position()
        for _ in range(rng.randint(1, 30)):
            legal = pos.gen_legal()
            if not legal:
                break
            if pos.undo and not pos.in_check() and rng.random() < 0.1:
                pos.make_null()
            else:
                pos.make(rng.choice(legal))
        fen = pos.to_fen()
        for nn in (None, other, net, other_b, None, other_b, other):
            engine.set_network(nn)
            pos.refresh_nnue()
            if pos.to_fen() != fen:
                bad.append("refresh changed position " + fen)
        while pos.undo and not bad:
            if pos.undo[-1][0] == 0:
                pos.unmake_null()
            else:
                pos.unmake()
            if len(pos.acc_w) != 8 or pos.nnue_fill() != fresh_accs(pos):
                bad.append("unwind after switch " + pos.to_fen())
            pos.evaluate()
    engine.set_network(net)
    check("network switch rewrites history accumulators", not bad,
          bad[0] if bad else "")

    # A real search leaves the accumulators exactly as it found them.
    pos = Position(NN_FENS[1])
    before = pos.nnue_fill()
    Searcher().search(pos, max_depth=3, info=False)
    check("search restores accumulators", pos.nnue_fill() == before
          and before == fresh_accs(pos))

    # Integer inference matches the contract (bucket included), computed
    # independently.
    mism = [f for f in NN_FENS + NN_FENS_SPARSE if Position(f).evaluate()
            != reference_nn_eval(net, f)]
    check("evaluate() matches contract reference", not mism,
          mism[0] if mism else "")


def test_nnue_symmetry(net):
    print("nnue symmetry (H=%d, B=%d%s):"
          % (net.hidden, net.buckets, ", KB=%d" % net.king_buckets
             if net.king_buckets > 1 else ""))
    engine.set_network(net)
    fens = list(NN_FENS + NN_FENS_SPARSE)
    rng = random.Random(11)
    for _ in range(4 if QUICK else 20):
        pos = Position()
        for _ in range(rng.randint(10, 60)):
            legal = pos.gen_legal()
            if not legal:
                break
            pos.make(rng.choice(legal))
        fens.append(pos.to_fen())
    asym = [f for f in fens
            if Position(f).evaluate() != Position(mirror_fen(f)).evaluate()]
    check("NN eval of mirrored position is identical (stm-relative)",
          not asym, asym[0] if asym else "")
    nonzero = [Position(f).evaluate() for f in fens]
    check("random test net produces varied evals", len(set(nonzero)) > 3)
    if net.buckets > 1:
        used = set(engine.nnue_bucket(Position(f).npieces, net.buckets)
                   for f in fens)
        check("positions span output buckets", len(used) >= 6,
              str(sorted(used)))


# FENs where kings can cross king-bucket boundaries and the d/e file
# boundary: castling both sides for both colours, en passant, promotions
# (incl. capture-promotions) and bare-king endgames.
KB_FENS = [
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq d3 0 3",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/3k4/8/3pP3/8/8/3K4 b - e3 0 1",
    "8/8/8/3k4/8/8/2P5/3K4 w - - 0 1",
]


def test_nnue_king_buckets(net, label):
    """ZNN3 (king-bucketed) incremental accumulators, row tables, refreshes
    and the left-right mirror."""
    print("nnue king buckets %s (H=%d, B=%d, KB=%d, mirror=%d):"
          % (label, net.hidden, net.buckets, net.king_buckets, net.mirror))
    engine.set_network(net)

    def fresh_accs(pos):
        f = Position(pos.to_fen())
        return f.acc_w, f.acc_b

    def tables_ok(pos):
        return (pos.nn_w is net.rows_for(engine.WHITE,
                                         pos.king_sq[engine.WHITE]) and
                pos.nn_b is net.rows_for(engine.BLACK,
                                         pos.king_sq[engine.BLACK]))

    def kstate(pos, c):
        ksq = engine.SQ64[pos.king_sq[c]] ^ (0 if c == engine.WHITE else 56)
        return engine.nnue_king_state(ksq, net.mirror, net.kb_table)

    rng = random.Random(net.king_buckets * 7 + net.mirror)
    bad = []
    seen = set()
    games = 24 if QUICK else 80
    for g in range(games):
        pos = Position(KB_FENS[g % len(KB_FENS)])
        history = []
        for ply in range(120):
            legal = pos.gen_legal()
            if not legal:
                break
            if not pos.in_check() and rng.random() < 0.08:
                pos.make_null()
                history.append(None)
                seen.add("null")
            else:
                kmoves = [x for x in legal
                          if pos.board[x & 127] & 7 == engine.KING]
                special = [x for x in legal if x >> 14]
                r = rng.random()
                m = rng.choice(special if special and r < 0.35 else
                               kmoves if kmoves and r < 0.75 else legal)
                frm, to = m & 127, (m >> 7) & 127
                c = pos.side
                if (m >> 14) & 7:
                    seen.add("capture-promo" if pos.board[to] else "promo")
                if m >> 17 == engine.FLAG_EP:
                    seen.add("ep")
                if m >> 17 == engine.FLAG_CASTLE:
                    seen.add("castle-%s-%s" % ("wb"[c],
                                               "k" if to > frm else "q"))
                before = kstate(pos, c) if kmoves else None
                pos.make(m)
                if pos.board[to] & 7 == engine.KING:
                    after = kstate(pos, c)
                    if after[0] != before[0]:
                        seen.add("bucket-change")
                    if after[1] != before[1]:
                        seen.add("d/e-crossing")
                history.append(m)
            if not tables_ok(pos):
                bad.append("tables " + pos.to_fen())
                break
            # Exercise every way a pending (lazy) refresh gets filled:
            # evaluate() first, an explicit check, or neither (the next
            # make() / make_null() fills it).
            r = rng.random()
            if r < 0.3:
                history.append(None)
                continue
            if r < 0.6 and pos.evaluate() != \
                    reference_nn_eval(net, pos.to_fen()):
                bad.append("eval " + pos.to_fen())
                break
            history.append(pos.nnue_fill())
            if pos.nnue_fill() != fresh_accs(pos):
                bad.append("make " + pos.to_fen())
                break
        while history and not bad:
            acc = history.pop()
            if acc is not None and pos.nnue_fill() != acc:
                bad.append("restore " + pos.to_fen())
                break
            m = history.pop()
            if m is None:
                pos.unmake_null()
            else:
                pos.unmake()
            if pos.nnue_fill() != fresh_accs(pos) or \
                    not tables_ok(pos):
                bad.append("unmake " + pos.to_fen())
        if bad:
            break
    check("%d king-heavy playouts: incremental == from scratch after "
          "every make/unmake/null" % games, not bad, bad[0] if bad else "")
    want = {"null", "ep", "promo", "capture-promo", "castle-w-k",
            "castle-w-q", "castle-b-k", "castle-b-q", "bucket-change"}
    if net.mirror:
        want.add("d/e-crossing")
    check("playouts covered king-bucket changes%s, castling (both sides, "
          "both colours), ep, (capture-)promotions, null moves"
          % (", d/e crossings" if net.mirror else ""),
          seen >= want, "missing %s" % sorted(want - seen))

    # Perft-tree walk: every move from the castling FENs, two plies deep.
    bad = []

    def walk(pos, depth):
        accs = pos.nnue_fill()
        if accs != fresh_accs(pos) or not tables_ok(pos):
            bad.append("make " + pos.to_fen())
            return
        if depth == 0:
            return
        for m in pos.gen_moves():
            pos.make(m)
            if not pos.attacked(pos.king_sq[pos.side ^ 1], pos.side):
                walk(pos, depth - 1)
            pos.unmake()
            if pos.nnue_fill() != accs or not tables_ok(pos):
                bad.append("unmake " + pos.to_fen())
                return
    for fen in KB_FENS[:4]:
        walk(Position(fen), 2)
    check("perft-tree walks from castling positions", not bad,
          bad[0] if bad else "")

    # Search restores everything; eval matches the reference everywhere.
    pos = Position(KB_FENS[0])
    before = (pos.acc_w, pos.acc_b, pos.nn_w, pos.nn_b)
    Searcher().search(pos, max_depth=3, info=False)
    check("search restores accumulators and row tables",
          (pos.acc_w, pos.acc_b, pos.nn_w, pos.nn_b) == before)
    fens = NN_FENS + NN_FENS_SPARSE + KB_FENS
    mism = [f for f in fens
            if Position(f).evaluate() != reference_nn_eval(net, f)]
    check("evaluate() matches contract reference (king buckets)", not mism,
          mism[0] if mism else "")
    asym = [f for f in fens
            if Position(f).evaluate() != Position(mirror_fen(f)).evaluate()]
    check("colour-flip mirror symmetry", not asym, asym[0] if asym else "")
    if net.mirror:
        lr = [f for f in fens if Position(f).evaluate()
              != Position(flip_files_fen(f)).evaluate()]
        check("mirror=1: left-right flipped position evaluates the same",
              not lr, lr[0] if lr else "")
    # Distinct king buckets really give distinct evals.
    evals = set(Position("8/8/8/3k4/8/8/2P5/%s w - - 0 1" % k).evaluate()
                for k in ("K7", "1K6", "2K5", "3K4", "8/K7", "8/8/K7"))
    check("king placement changes the eval", len(evals) >= 3,
          str(sorted(evals)))


def test_nnue_znn3_loader(path, path2_same):
    """ZNN3 loader: header fields, rejections, and KB=1/mirror=0 ZNN3 ==
    the ZNN2 net with the same weights."""
    print("nnue ZNN3 loader:")
    net = engine.load_network(path)
    mirror, table = king_bucket_layout(4)
    check("loads ZNN3 test net (H=%d, B=8, KB=4, mirror)" % TEST_NET_H,
          net.hidden == TEST_NET_H and net.buckets == 8 and
          net.king_buckets == 4 and net.mirror == 1 and net.format == 3 and
          list(net.kb_table) == table and len(net.ft_rows) == 4 * 768)
    check("ZNN1/ZNN2 nets load as KB=1, mirror=0, zero table",
          all(n.king_buckets == 1 and n.mirror == 0 and n.ktab is None and
              n.kb_table == (0,) * 64 and n.format == f
              for n, f in ((engine.load_network(path2_same[0]), 1),
                           (engine.load_network(path2_same[1]), 2))))
    with open(path, "rb") as f:
        data = f.read()
    hdr = data[:81]
    body = data[81:]

    def with_table(i, v):
        t = bytearray(hdr)
        t[17 + i] = v
        return bytes(t) + body
    for label, blob in (
            ("ZNN3 truncated", data[:-1]),
            ("ZNN3 trailing byte", data + b"\0"),
            ("ZNN3 header only", hdr),
            ("ZNN3 truncated header", hdr[:40]),
            ("ZNN3 table value == KB", with_table(5, 4)),
            ("ZNN3 table value 255 (unused e-h entry)", with_table(63, 255)),
            ("ZNN3 mirror byte 2", hdr[:16] + b"\2" + hdr[17:] + body),
            ("ZNN3 KB=0", hdr[:12] + struct.pack("<i", 0) + hdr[16:] + body),
            ("ZNN3 KB=65", hdr[:12] + struct.pack("<i", 65) + hdr[16:]
             + body),
            ("ZNN3 wrong KB (3)", hdr[:12] + struct.pack("<i", 3)
             + bytes(hdr[16:17]) + bytes(min(v, 2) for v in hdr[17:81])
             + body),
            ("ZNN3 wrong KB (5)", hdr[:12] + struct.pack("<i", 5) + hdr[16:]
             + body),
            ("ZNN3 B=0", hdr[:8] + struct.pack("<i", 0) + hdr[12:] + body),
            ("ZNN3 wrong H", hdr[:4] + struct.pack("<i", 17) + hdr[8:]
             + body)):
        check_rejected(label, blob)

    # ZNN3 with KB=1, mirror=0 is exactly the ZNN2 net it was built from.
    with open(path2_same[1], "rb") as f:
        d2 = f.read()
    same_dir = tempfile.mkdtemp(prefix="zimua-nn-")
    same = os.path.join(same_dir, "same3.nnue")
    fens = NN_FENS + NN_FENS_SPARSE + KB_FENS
    try:
        with open(same, "wb") as f:
            f.write(b"ZNN3" + d2[4:12] + struct.pack("<i", 1) + b"\0"
                    + bytes(64) + d2[12:])
        n3 = engine.load_network(same)
        engine.set_network(engine.load_network(path2_same[1]))
        want = [Position(f).evaluate() for f in fens]
        engine.set_network(n3)
        got = [Position(f).evaluate() for f in fens]
        check("ZNN3 KB=1 mirror=0 == the same ZNN2 net", got == want and
              n3.format == 3 and n3.ktab is None, "got %s" % got)
        # Same FT block in every king bucket, no mirror: also identical.
        with open(same, "wb") as f:
            ft = d2[12:12 + 2 * 768 * TEST_NET_H]
            f.write(b"ZNN3" + d2[4:12] + struct.pack("<i", 3) + b"\0"
                    + bytes(i % 3 for i in range(64)) + ft * 3 + d2[12 + len(ft):])
        engine.set_network(engine.load_network(same))
        got = [Position(f).evaluate() for f in fens]
        check("ZNN3 KB=3 with identical blocks == the same ZNN2 net",
              got == want, "got %s" % got)
    finally:
        os.remove(same)
        os.rmdir(same_dir)
    engine.set_network(net)


def test_nnue_uci(net_path, net2_path, net3_path=None):
    print("uci eval options:")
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
        check("declares EvalFile option",
              any("option name EvalFile type string" in l for l in lines))
        check("declares UseNNUE option",
              any("option name UseNNUE type check default true" in l
                  for l in lines))
        check("reports eval in use on uci",
              any(l.startswith("info string eval:") for l in lines))

        send("setoption name EvalFile value %s" % net_path)
        send("position fen %s" % NN_FENS[1])
        send("isready")
        lines = read_until("readyok")
        check("EvalFile loads net (ZNN1 note has no B=)",
              any("info string eval: NNUE" in l and
                  "(H=%d) " % TEST_NET_H in l for l in lines), str(lines))
        send("eval")
        send("isready")
        lines = read_until("readyok")
        want_nn = reference_nn_eval(engine.load_network(net_path),
                                    NN_FENS[1])
        check("eval prints NNUE and HCE",
              any(l == "info string NNUE eval (side to move): %d cp"
                  % want_nn for l in lines)
              and any("HCE eval" in l for l in lines), str(lines))
        send("go depth 3")
        lines = read_until("bestmove", timeout=30)
        check("search with NNUE -> bestmove",
              any(l.startswith("bestmove") and "0000" not in l
                  for l in lines))

        # Bucketed ZNN2 net: reported with B=, eval matches the reference.
        send("setoption name EvalFile value %s" % net2_path)
        send("position fen %s" % NN_FENS_SPARSE[4])
        send("isready")
        lines = read_until("readyok")
        check("EvalFile loads ZNN2 net (H=%d, B=8)" % TEST_NET_H,
              any("info string eval: NNUE" in l and
                  "(H=%d, B=8) " % TEST_NET_H in l for l in lines),
              str(lines))
        send("eval")
        send("isready")
        lines = read_until("readyok")
        want_nn = reference_nn_eval(engine.load_network(net2_path),
                                    NN_FENS_SPARSE[4])
        check("eval prints bucketed NNUE score",
              any(l == "info string NNUE eval (side to move): %d cp"
                  % want_nn for l in lines), str(lines))
        send("go depth 3")
        lines = read_until("bestmove", timeout=30)
        check("search with ZNN2 net -> bestmove",
              any(l.startswith("bestmove") and "0000" not in l
                  for l in lines))
        if net3_path:
            # King-bucketed ZNN3 net: reported with KB= and mirror.
            send("setoption name EvalFile value %s" % net3_path)
            send("position fen %s" % KB_FENS[0])
            send("isready")
            lines = read_until("readyok")
            check("EvalFile loads ZNN3 net (H=%d, B=8, KB=4, mirror)"
                  % TEST_NET_H,
                  any("info string eval: NNUE" in l and
                      "(H=%d, B=8, KB=4, mirror) " % TEST_NET_H in l
                      for l in lines), str(lines))
            send("eval")
            send("isready")
            lines = read_until("readyok")
            want_nn = reference_nn_eval(engine.load_network(net3_path),
                                        KB_FENS[0])
            check("eval prints king-bucketed NNUE score",
                  any(l == "info string NNUE eval (side to move): %d cp"
                      % want_nn for l in lines), str(lines))
            send("go depth 3")
            lines = read_until("bestmove", timeout=30)
            check("search with ZNN3 net -> bestmove",
                  any(l.startswith("bestmove") and "0000" not in l
                      for l in lines))
        # A corrupt ZNN2 file falls back to the HCE.
        bad_dir = tempfile.mkdtemp(prefix="zimua-nn-")
        bad_path = os.path.join(bad_dir, "short.nnue")
        try:
            with open(net2_path, "rb") as f:
                blob = f.read()
            with open(bad_path, "wb") as f:
                f.write(blob[:-3])
            send("setoption name EvalFile value %s" % bad_path)
            send("isready")
            lines = read_until("readyok")
            check("short ZNN2 EvalFile -> HCE fallback",
                  any("info string eval: HCE" in l and "unusable" in l
                      for l in lines), str(lines))
            send("go depth 2")
            lines = read_until("bestmove", timeout=30)
            check("search after ZNN2 fallback -> bestmove",
                  any(l.startswith("bestmove") for l in lines))
        finally:
            if os.path.exists(bad_path):
                os.remove(bad_path)
            os.rmdir(bad_dir)
        send("setoption name EvalFile value %s" % net_path)
        send("position fen %s" % NN_FENS[1])

        send("setoption name UseNNUE value false")
        send("isready")
        lines = read_until("readyok")
        check("UseNNUE false -> HCE",
              any("info string eval: HCE" in l for l in lines))
        send("eval")
        send("isready")
        lines = read_until("readyok")
        check("eval without net prints HCE only",
              not any("NNUE eval" in l for l in lines)
              and any("HCE eval" in l for l in lines))

        send("setoption name UseNNUE value true")
        send("isready")
        lines = read_until("readyok")
        check("UseNNUE true -> NNUE again",
              any("info string eval: NNUE" in l for l in lines))

        # Switching eval mid-session must clear the TT: a repeated search
        # must not replay the previous evaluator's scores (TT cutoffs would
        # cut the node count drastically).
        send("position fen %s" % NN_FENS[1])
        send("setoption name UseNNUE value false")
        send("go depth 4")
        lines = read_until("bestmove", timeout=60)
        hce = [l for l in lines if l.startswith("info depth 4 ")]
        send("setoption name UseNNUE value true")
        send("go depth 4")
        read_until("bestmove", timeout=60)
        send("setoption name UseNNUE value false")
        send("go depth 4")
        lines = read_until("bestmove", timeout=60)
        hce2 = [l for l in lines if l.startswith("info depth 4 ")]

        def strip(ls):
            return [l.split(" nps ")[0] for l in ls]
        check("eval switch clears TT (same HCE search twice)",
              hce and strip(hce) == strip(hce2), "%s vs %s" % (hce, hce2))
        send("setoption name UseNNUE value true")

        # EvalFile paths keep runs of whitespace; re-setting the same path
        # reloads a file that was overwritten on disk.
        sp_dir = tempfile.mkdtemp(prefix="zimua  sp ")
        sp_path = os.path.join(sp_dir, "my  net.nnue")
        try:
            write_test_net(sp_path)
            send("setoption name EvalFile value %s" % sp_path)
            send("isready")
            lines = read_until("readyok")
            check("EvalFile path with double spaces loads",
                  any("info string eval: NNUE" in l and sp_path in l
                      for l in lines), str(lines))
            time.sleep(0.05)
            write_test_net(sp_path, hidden=8, seed=3)
            send("setoption name EvalFile value %s" % sp_path)
            send("isready")
            lines = read_until("readyok")
            check("EvalFile re-set reloads an overwritten net",
                  any("info string eval: NNUE" in l and "H=8" in l
                      for l in lines), str(lines))
        finally:
            if os.path.exists(sp_path):
                os.remove(sp_path)
            os.rmdir(sp_dir)

        send("setoption name EvalFile value does-not-exist.nnue")
        send("isready")
        lines = read_until("readyok")
        check("missing EvalFile -> HCE fallback",
              any("HCE" in l and "not found" in l for l in lines))
        send("position startpos moves e2e4")
        send("go depth 2")
        lines = read_until("bestmove", timeout=30)
        check("search after fallback -> bestmove",
              any(l.startswith("bestmove") for l in lines))
        send("quit")
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_training_data():
    """nnue/datagen.py games from start positions with a piece window, and
    nnue/pgn_positions.py (the latter only with python-chess)."""
    print("training data (datagen --start-fens / --min-men, pgn_positions):")
    nnue_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "nnue")
    if nnue_dir not in sys.path:
        sys.path.insert(0, nnue_dir)
    import datagen
    start = ("r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R2QKB1R"
             " w KQ - 0 8")
    rng = random.Random(5)
    games = []
    for _ in range(2):
        records, result = datagen.play_game(Searcher(), rng, 300,
                                            engine.MAX_PLY, start, (10, 24))
        games.append((records, result))
    ok_result = all(r in (0.0, 0.5, 1.0) for _, r in games)
    check("seeded games end with a result", ok_result,
          str([r for _, r in games]))
    men = [Position(f).npieces for recs, _ in games for f, _ in recs]
    check("seeded games record only 10-24 men", bool(men) and
          all(10 <= m <= 24 for m in men),
          "%d records, men %s..%s" % (len(men), min(men or [0]),
                                      max(men or [0])))
    fd, path = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w") as f:
        f.write("# comment\n\n%s\n%s;12;1\n" % (start, START_FEN))
    try:
        fens = datagen.read_start_fens(path)
    finally:
        os.remove(path)
    check("read_start_fens skips comments, keeps the FEN field",
          fens == [start, START_FEN], str(fens))

    try:
        import chess  # noqa: F401
    except ImportError:
        print("  pgn_positions: skipped (python-chess not installed)")
        return
    import pgn_positions
    game = ('[Event "t"]\n[White "Zimua"]\n[Black "X"]\n[Result "1-0"]\n\n'
            "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6 5. O-O 1-0\n\n")
    tmp = tempfile.mkdtemp(prefix="zimua-pgn-")
    pgn, out, st = (os.path.join(tmp, n) for n in ("g.pgn", "o.txt", "s.txt"))
    with open(pgn, "w") as f:
        f.write(game + game.replace("1-0", "*"))  # 2nd: unfinished
    try:
        pgn_positions.main([pgn, "--out", out, "--starts", st,
                            "--starts-max-men", "31", "--skip-plies", "1"])
        with open(out) as f:
            lines = f.read().splitlines()
        with open(st) as f:
            starts = f.read().splitlines()
    finally:
        for n in (pgn, out, st):
            if os.path.exists(n):
                os.remove(n)
        os.rmdir(tmp)
    # Plies 1..8 have a next move; the ones before Bxc6 and dxc6 are
    # captures, so 6 quiet positions remain; only the last (after dxc6)
    # has 30 men, the rest 32.
    check("pgn_positions keeps quiet positions with the game result",
          len(lines) == 6 and all(l.endswith(";0;1") for l in lines),
          str(len(lines)))
    check("pgn_positions --starts uses its own piece window",
          len(starts) == 1 and starts[0].startswith("r1bqkbnr/1pp2ppp/p1p5"),
          str(starts))


def run_rules_and_search(label, eval_specific, perft_cap=None):
    print("=== %s ===" % label)
    test_perft(perft_cap)
    test_incremental_state()
    test_search_tactics(eval_specific)
    test_eval_terms()
    test_draw_rules()
    test_against_python_chess()


def main():
    t0 = time.time()
    if SYZYGY_ONLY:
        test_syzygy()
        print()
        if failures:
            print("FAILED (%d): %s" % (len(failures), ", ".join(failures)))
            sys.exit(1)
        print("All tests passed in %.1fs." % (time.time() - t0))
        return
    default_net = engine.NETWORK   # shipped net, if nnue/zimua.nnue exists
    tmpdir = tempfile.mkdtemp(prefix="zimua-test-")
    test_net_path = os.path.join(tmpdir, "test.nnue")
    write_test_net(test_net_path)
    test_net = engine.load_network(test_net_path)
    test_net2_path = os.path.join(tmpdir, "test-b8.nnue")
    write_test_net(test_net2_path, buckets=8)
    test_net2 = engine.load_network(test_net2_path)
    test_net3_path = os.path.join(tmpdir, "test-kb4.nnue")
    write_test_net3(test_net3_path, kbuckets=4)
    test_net3 = engine.load_network(test_net3_path)
    test_net3b_path = os.path.join(tmpdir, "test-kb32.nnue")
    write_test_net3(test_net3b_path, kbuckets=32, seed=404)
    test_net3b = engine.load_network(test_net3b_path)
    # KB=8 layout without the mirror (all 64 entries used as-is).
    test_net3c_path = os.path.join(tmpdir, "test-kb8-nomirror.nnue")
    write_test_net3(test_net3c_path, kbuckets=8, seed=505, mirror=0,
                    table=[(sq >> 3) for sq in range(64)])
    test_net3c = engine.load_network(test_net3c_path)
    try:
        engine.set_network(None)
        run_rules_and_search("hand-crafted eval", True)
        if default_net is not None:
            engine.set_network(default_net)
            run_rules_and_search("NNUE %s" % default_net.path, True,
                                 200000 if QUICK else None)
        else:
            engine.set_network(test_net)
            run_rules_and_search("NNUE random test net (no shipped net)",
                                 False, 100000 if QUICK else None)
        print("=== NNUE ===")
        test_nnue_loader(test_net_path, test_net2_path)
        engine.set_network(None)
        test_piece_count()
        for net in (test_net, test_net2):
            test_nnue_incremental(net)
            test_nnue_symmetry(net)
        test_nnue_znn3_loader(test_net3_path, (test_net_path,
                                               test_net2_path))
        for net, label in ((test_net3, "KB=4 mirror"),
                           (test_net3b, "KB=32 mirror"),
                           (test_net3c, "KB=8 no mirror")):
            test_nnue_king_buckets(net, label)
        test_nnue_incremental(test_net3)
        test_nnue_symmetry(test_net3)
        engine.set_network(None)
        test_training_data()
        engine.set_network(default_net)
        test_uci()
        test_syzygy()
        test_nnue_uci(test_net_path, test_net2_path, test_net3_path)
    finally:
        engine.set_network(default_net)
        for pth in (test_net_path, test_net2_path, test_net3_path,
                    test_net3b_path, test_net3c_path):
            os.remove(pth)
        os.rmdir(tmpdir)
    dt = time.time() - t0
    print()
    if failures:
        print("FAILED (%d): %s" % (len(failures), ", ".join(failures)))
        sys.exit(1)
    print("All tests passed in %.1fs." % dt)


if __name__ == "__main__":
    main()
