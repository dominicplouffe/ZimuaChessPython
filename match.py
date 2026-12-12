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
    python match.py --option1 SyzygyPath=/path/to/syzygy  # UCI option for e1

Games are played in color-swapped pairs from a built-in book of short
opening lines, refereed move-by-move (an illegal move or crash loses the
game). Long lopsided or dead-drawn games are adjudicated early using both
engines' reported scores.
"""

import argparse
import math
import random
import subprocess
import sys
import time

try:
    import chess
    import chess.pgn
except ImportError:
    sys.exit("match.py needs python-chess for refereeing:\n"
             "  .venv/bin/pip install -r requirements.txt\n"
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
    # --- expansion 2026-07-11: small books produce correlated games ---
    "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4",              # Ruy Berlin
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7",    # Ruy Closed
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6 e1g1 f7f6",    # Ruy Exchange
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5",              # Two Knights d3
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6",    # Pianissimo
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 b2b4 c5b4 c2c3 b4a5",    # Evans Gambit
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6",    # Scotch main
    "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 d2d4 e5d4 f3d4 f8b4",    # Scotch Four Knights
    "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1b5 f8b4",              # Four Knights Spanish
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5",    # Petroff Classical
    "e2e4 e7e5 g1f3 g8f6 d2d4 f6e4 f1d3 d7d5 f3e5 f8d6",    # Petroff Steinitz
    "e2e4 e7e5 f2f4 e5f4 g1f3 g7g5 h2h4 g5g4 f3e5",         # KGA Kieseritzky
    "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6 c2c3 g8f6",              # KG Declined
    "e2e4 e7e5 b1c3 g8f6 g2g3 d7d5 e4d5 f6d5",              # Vienna g3
    "e2e4 e7e5 d2d4 e5d4 d1d4 b8c6 d4e3 g8f6",              # Center Game
    "e2e4 e7e5 d2d4 e5d4 c2c3 d7d5 e4d5 d8d5 c3d4 b8c6",    # Danish declined
    "e2e4 e7e5 g1f3 d7d6 d2d4 e5d4 f3d4 g8f6 b1c3 f8e7",    # Philidor
    "e2e4 e7e5 g1f3 b8c6 c2c3 g8f6 d2d4 f6e4",              # Ponziani
    "e2e4 e7e5 f1c4 g8f6 d2d3 c7c6 g1f3 d7d5",              # Bishop's Opening
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f1c4 g8f6 e4e5 d7d5",    # Scotch Gambit
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6",    # Sicilian Dragon
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",    # Najdorf
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 b8c6",    # Sicilian Classical
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5",    # Sveshnikov
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6",              # Sicilian Kan
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6 b1c3 d8c7",    # Taimanov
    "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4 g1f3 b8c6",    # Alapin 2...Nf6
    "e2e4 c7c5 c2c3 d7d5 e4d5 d8d5 d2d4 g8f6",              # Alapin 2...d5
    "e2e4 c7c5 g1f3 b8c6 f1b5 g7g6 e1g1 f8g7",              # Rossolimo
    "e2e4 c7c5 g1f3 d7d6 f1b5 c8d7 b5d7 d8d7 c2c4",         # Moscow
    "e2e4 c7c5 b1c3 b8c6 f2f4 g7g6 g1f3 f8g7",              # Grand Prix
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g7g6 b1c3 f8g7",    # Accelerated Dragon
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g7g6 c2c4 f8g7",    # Maroczy Bind
    "e2e4 c7c5 d2d4 c5d4 c2c3 g8f6 e4e5 f6d5",              # Smith-Morra declined
    "e2e4 c7c5 d2d4 c5d4 c2c3 d4c3 b1c3 b8c6 g1f3 d7d6",    # Smith-Morra accepted
    "e2e4 c7c5 g1f3 e7e6 d2d3 b8c6 g2g3 d7d5 b1d2 g8f6 f1g2 f8e7",  # KIA vs Sicilian
    "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 d2d3 d7d6 f2f4 e7e6",  # Closed Sicilian f4
    "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5",              # French Winawer
    "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6 e4e5 f6d7 f1d3 c7c5",    # French Tarrasch
    "e2e4 e7e6 d2d4 d7d5 e4d5 e6d5 g1f3 g8f6 f1d3 f8d6",    # French Exchange
    "e2e4 e7e6 d2d4 d7d5 b1c3 d5e4 c3e4 b8d7 g1f3 g8f6",    # French Rubinstein
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6 g1f3 d8b6",    # French Advance main
    "e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 c2c4 g8f6 b1c3 e7e6",    # Caro Panov
    "e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 f1d3 b8c6 c2c3 g8f6",    # Caro Exchange
    "e2e4 c7c6 b1c3 d7d5 g1f3 c8g4 h2h3 g4f3 d1f3 e7e6",    # Caro Two Knights
    "e2e4 c7c6 d2d4 d7d5 f2f3 e7e6 b1c3 g8f6",              # Caro Fantasy
    "e2e4 d7d5 e4d5 g8f6 d2d4 f6d5 g1f3 g7g6",              # Scandinavian Modern
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5d6 d2d4 g8f6 g1f3 a7a6",    # Scandinavian Qd6
    "e2e4 g8f6 e4e5 f6d5 c2c4 d5b6 d2d4 d7d6",              # Alekhine Four Pawns setup
    "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 c8g4",              # Alekhine Modern
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 f2f4 f8g7 g1f3 c7c5",    # Pirc Austrian
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 g1f3 f8g7 f1e2 e8g8",    # Pirc Classical
    "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 f2f4 g8f6",              # Modern Defence
    "e2e4 b7b6 d2d4 c8b7 f1d3 e7e6 g1f3 c7c5",              # Owen's Defence
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 c7c6",    # QGD Exchange
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 g1f3 f8b4",              # QGD Ragozin
    "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6 c1g5 f8e7 e2e3 e8g8",    # QGD Orthodox
    "d2d4 d7d5 c2c4 d5c4 e2e4 e7e5 g1f3 e5d4 f1c4 b8c6",    # QGA Central
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5",    # QGA Classical
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5",    # Slav Main
    "d2d4 d7d5 c2c4 c7c6 c4d5 c6d5 b1c3 g8f6 g1f3 b8c6",    # Slav Exchange
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 e2e3 b8d7",    # Semi-Slav
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 c1g5 d5c4",    # Semi-Slav Botvinnik
    "d2d4 d7d5 c2c4 b8c6 b1c3 d5c4 g1f3 g8f6",              # Chigorin
    "d2d4 d7d5 c2c4 e7e5 d4e5 d5d4 g1f3 b8c6",              # Albin
    "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 d5c4 g1f3 f8e7",    # Catalan Open
    "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7 g1f3 e8g8",    # Catalan Closed
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5",  # KID Classical
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 f2f3 e8g8",    # KID Samisch
    "d2d4 g8f6 c2c4 g7g6 g1f3 f8g7 g2g3 e8g8 f1g2 d7d6",    # KID Fianchetto
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7",  # Grunfeld Exchange
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 g1f3 f8g7 d1b3 d5c4 b3c4 e8g8",  # Grunfeld Russian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5",    # Nimzo Rubinstein
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 d1c2 e8g8",              # Nimzo Classical
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 f2f3 d7d5",              # Nimzo f3
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7",    # QID Fianchetto
    "d2d4 g8f6 c2c4 e7e6 g1f3 f8b4 c1d2 d8e7",              # Bogo-Indian
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5 c4b5 a7a6 b5a6 g7g6",    # Benko
    "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6 e2e4 g7g6",  # Modern Benoni
    "d2d4 g8f6 c2c4 e7e5 d4e5 f6g4 c1f4 b8c6 g1f3 f8b4",    # Budapest
    "d2d4 g8f6 c2c4 d7d6 b1c3 e7e5 g1f3 b8d7 e2e4 f8e7",    # Old Indian
    "d2d4 f7f5 g2g3 g8f6 f1g2 g7g6 g1f3 f8g7 e1g1 e8g8",    # Dutch Leningrad
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 d7d5 e1g1 f8d6",    # Dutch Stonewall
    "d2d4 g8f6 c1g5 f6e4 g5f4 c7c5 f2f3 e4f6",              # Trompowsky
    "d2d4 d7d5 g1f3 g8f6 c1f4 c7c5 e2e3 b8c6 c2c3 e7e6",    # London main
    "d2d4 g8f6 g1f3 g7g6 c1f4 f8g7 e2e3 d7d6 h2h3 e8g8",    # London vs KID
    "d2d4 g8f6 g1f3 e7e6 c1g5 c7c5 e2e3 f8e7",              # Torre
    "d2d4 d7d5 g1f3 g8f6 e2e3 e7e6 f1d3 c7c5 c2c3 b8c6",    # Colle
    "d2d4 d7d5 g1f3 g8f6 e2e3 e7e6 f1d3 c7c5 b2b3 b8c6",    # Colle-Zukertort
    "c2c4 e7e5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 d2d3 d7d6",    # English Closed
    "c2c4 e7e5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 e2e4 d7d6",    # English Botvinnik
    "c2c4 c7c5 g1f3 g8f6 g2g3 b7b6 f1g2 c8b7 e1g1 e7e6",    # English Hedgehog
    "c2c4 g8f6 b1c3 e7e6 e2e4 d7d5 e4e5 d5d4 e5f6 d4c3",    # Flohr-Mikenas
    "c2c4 g8f6 b1c3 d7d5 c4d5 f6d5 g2g3 g7g6 f1g2 d5b6",    # Anglo-Grunfeld
    "c2c4 c7c5 b1c3 b8c6 g1f3 g8f6 g2g3 d7d5 c4d5 f6d5",    # Symmetric English
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d3 e8g8",    # KIA
    "g1f3 d7d5 c2c4 c7c6 b2b3 g8f6 g2g3 c8f5 f1g2 e7e6",    # Reti Capablanca
    "g1f3 d7d5 c2c4 d5c4 e2e3 g8f6 f1c4 e7e6",              # Reti gambit
    "g1f3 g8f6 g2g3 g7g6 b2b3 f8g7 c1b2 e8g8 f1g2 d7d6",    # Double fianchetto
    "b2b3 e7e5 c1b2 b8c6 e2e3 g8f6 f1b5 f8d6",              # Larsen
    "b2b3 d7d5 c1b2 c7c5 e2e3 b8c6 g1f3 g8f6",              # Nimzo-Larsen
    "f2f4 d7d5 g1f3 g8f6 e2e3 g7g6 f1e2 f8g7 e1g1 e8g8",    # Bird
]

WIN_ADJ_SCORE = 700    # centipawns, from white's perspective
WIN_ADJ_PLIES = 4      # consecutive plies both engines must agree
DRAW_ADJ_SCORE = 15
DRAW_ADJ_PLIES = 8
DRAW_ADJ_MIN_PLY = 100
MATE_SCORE = 30000


# Fixed warm-up run by every engine process after it starts. PyPy compiles
# each process's hot code from the positions it happens to see first, and
# two processes of the SAME engine that warmed up on different positions
# were measured searching ~14% apart for a whole match (identical-engine
# controls swung from -106 to +44 Elo). A node-limited warm-up does the
# same work in every process whatever its speed, so all processes compile
# from the same positions. Opening, middlegame and endgame positions.
WARMUP_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
    "r2q1rk1/1pp2ppp/p1np1n2/2b1p3/2B1P1b1/2PP1N2/PP1N1PPP/R1BQR1K1 w - - 0 9",
    "8/5pk1/6p1/3R4/8/6P1/5PK1/3r4 w - - 0 40",
]
WARMUP_NODES = 20000


class EngineProc:
    """One UCI engine subprocess."""

    def __init__(self, path, interpreter, movetime_ms, nodes=None,
                 options=None):
        self.path = path
        # UCI options sent after uciok, e.g. [("SyzygyPath", "/tb")]
        self.options = list(options or [])
        self.interpreter = interpreter
        self.movetime_ms = movetime_ms
        self.nodes = nodes  # fixed node budget per move (overrides movetime)
        self.name = path
        self.info = []  # "info string" lines from the handshake (e.g. eval)
        self.proc = None
        self.last_score = None  # cp from the mover's perspective

    def start(self):
        self.proc = subprocess.Popen(
            [self.interpreter, self.path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        lines = self.read_until("uciok", timeout=15)
        advertised = {}
        for line in lines:
            if line.startswith("id name "):
                self.name = line[8:].strip()
            elif line.startswith("option name "):
                opt = line[len("option name "):].split(" type ")[0].strip()
                advertised[opt.lower()] = opt
        resolved = []
        for key, value in self.options:
            # UCI option names are case-insensitive; refuse unknown ones so
            # a typo cannot silently leave an engine misconfigured.
            real = advertised.get(key.lower())
            if real is None:
                raise RuntimeError("%s: engine has no UCI option %r"
                                   % (self.name, key))
            self.send("setoption name %s value %s" % (real, value))
            resolved.append((real, value))
        self.options = resolved
        self.send("isready")
        lines += self.read_until("readyok", timeout=15)
        # Engines report setup details such as which evaluation is in use
        # ("info string eval: NNUE ... (H=32)"); keep them for the log.
        self.info = []
        for line in lines:
            if line.startswith("info string "):
                text = line[len("info string "):].strip()
                if text not in self.info:
                    self.info.append(text)

    def warm_up(self, nodes=WARMUP_NODES):
        """Identical node-limited searches on WARMUP_FENS (see there)."""
        if not nodes:
            return
        for fen in WARMUP_FENS:
            self.send("position fen " + fen)
            self.send("go nodes %d" % nodes)
            self.read_until("bestmove", timeout=nodes / 1000.0 + 30)
        self.new_game()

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
        if self.nodes:
            self.send("go nodes %d" % self.nodes)
            # Generous wall-clock allowance: assume the engine manages at
            # least 1k nps (CPython under load does ~50k).
            timeout = self.nodes / 1000.0 + 10
        else:
            self.send("go movetime %d" % self.movetime_ms)
            timeout = self.movetime_ms / 1000.0 + 10
        lines = self.read_until("bestmove", timeout=timeout)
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

    def restart(self, warmup_nodes=WARMUP_NODES):
        self.quit()
        self.start()
        self.warm_up(warmup_nodes)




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
    import re
    files = glob.glob(os.path.join(root_versions, "zimua-*.py"))

    def version_key(path):
        # zimua-1.10.py must sort after zimua-1.9.py: compare the numeric
        # parts as numbers, not as text ("1.2-e1" -> (1, 2, 'e', 1)).
        ver = os.path.basename(path)[len("zimua-"):-len(".py")]
        return [(0, int(t), "") if t.isdigit() else (1, 0, t)
                for t in re.findall(r"\d+|[A-Za-z]+", ver)]
    files.sort(key=version_key)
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
    ap.add_argument("--nodes", type=int, default=None,
                    help="fixed node budget per move (overrides --movetime). "
                         "Scheduler-immune: both engines get identical search "
                         "budgets, so results are valid even with other load "
                         "on the machine. Blind to speed costs — only use for "
                         "eval-shape/parameter changes, and confirm winners "
                         "with a solo wall-clock match before shipping.")
    ap.add_argument("--max-plies", type=int, default=250)
    ap.add_argument("--pgn", default=None, help="write games to this PGN file")
    ap.add_argument("--book-seed", type=int, default=1,
                    help="seed for shuffling the opening book (vary between "
                         "matches so repeats don't replay the same subset)")
    ap.add_argument("--restart-every", type=int, default=10,
                    help="restart both engines every N games, at a "
                         "colour-swapped pair boundary (default 10; 0 = "
                         "never). Each engine process runs at its own "
                         "JIT-dependent speed; restarting averages that "
                         "out instead of tilting the whole match")
    ap.add_argument("--warmup-nodes", type=int, default=WARMUP_NODES,
                    help="node budget per position of the identical warm-up "
                         "run after every engine start (default %d; 0 = "
                         "no warm-up)" % WARMUP_NODES)
    ap.add_argument("--option1", action="append", default=[],
                    metavar="NAME=VALUE",
                    help="UCI option for e1, sent after uciok (repeatable), "
                         "e.g. --option1 SyzygyPath=/path/to/syzygy")
    ap.add_argument("--option2", action="append", default=[],
                    metavar="NAME=VALUE", help="UCI option for e2 (repeatable)")
    args = ap.parse_args()

    def parse_options(items, flag):
        opts = []
        for item in items:
            name, sep, value = item.partition("=")
            if not sep or not name.strip():
                sys.exit("%s expects NAME=VALUE, got %r" % (flag, item))
            opts.append((name.strip(), value.strip()))
        return opts
    options1 = parse_options(args.option1, "--option1")
    options2 = parse_options(args.option2, "--option2")

    if args.restart_every < 0 or args.warmup_nodes < 0:
        ap.error("--restart-every and --warmup-nodes must be >= 0")
    # Restart only between colour-swapped pairs (an even game count), so
    # both games of a pair are played by the same two processes.
    restart_every = args.restart_every + (args.restart_every % 2)
    e2_path = args.e2 or newest_version()
    if not e2_path:
        sys.exit("no frozen versions found; create one with: python snapshot.py <ver>")

    for line in OPENINGS:  # validate the book
        b = chess.Board()
        for mv in line.split():
            move = chess.Move.from_uci(mv)
            if move not in b.legal_moves:
                sys.exit("illegal opening line: %s (at %s)" % (line, mv))
            b.push(move)

    book = list(OPENINGS)
    random.Random(args.book_seed).shuffle(book)

    e1 = EngineProc(args.e1, args.python1, args.movetime, args.nodes,
                    options1)
    e2 = EngineProc(e2_path, args.python2, args.movetime, args.nodes,
                    options2)
    try:
        e1.start()
        e2.start()
        e1.warm_up(args.warmup_nodes)
        e2.warm_up(args.warmup_nodes)
    except RuntimeError as exc:
        e1.quit()
        e2.quit()
        sys.exit("start-up failed: %s" % exc)
    budget = ("nodes %d" % args.nodes) if args.nodes \
        else ("movetime %dms" % args.movetime)
    print("match: %s (e1) vs %s (e2), %d games, %s" %
          (e1.name, e2.name, args.games // 2 * 2, budget), flush=True)
    print("  engines restart every %s games; warm-up %s" % (
        restart_every or "(never)",
        "%d nodes x %d positions" % (args.warmup_nodes, len(WARMUP_FENS))
        if args.warmup_nodes else "off"), flush=True)
    for tag, eng in (("e1", e1), ("e2", e2)):
        for name, value in eng.options:
            print("  %s %s: option %s = %s" % (tag, eng.name, name, value),
                  flush=True)
        for text in eng.info or ["(engine reported no info strings)"]:
            print("  %s %s: %s" % (tag, eng.name, text), flush=True)

    results = []
    pgn_games = []
    t0 = time.time()
    try:
        for pair in range(args.games // 2):
            if restart_every and pair and (2 * pair) % restart_every == 0:
                e1.restart(args.warmup_nodes)
                e2.restart(args.warmup_nodes)
            opening = book[pair % len(book)].split()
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
