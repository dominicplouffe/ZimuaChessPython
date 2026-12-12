#!/usr/bin/env python3
"""Instant fake UCI engine for tests: plays the first legal move.

  --score CP        report 'score cp CP' with every move (default 0)
  --crash-after N   exit abruptly on the (N+1)-th 'go'
  --fail-start      exit immediately (engine that cannot start)
  --setoption-log P append every setoption line to file P
  --delay S         think S seconds per move (sleeping, no CPU)
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests_support.chessutil import legal_moves  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--score", type=int, default=0)
    p.add_argument("--crash-after", type=int, default=-1)
    p.add_argument("--fail-start", action="store_true")
    p.add_argument("--setoption-log")
    p.add_argument("--delay", type=float, default=0.0)
    a = p.parse_args()
    if a.fail_start:
        sys.exit(1)
    fen, moves, gos = "startpos", [], 0
    for line in sys.stdin:
        t = line.split()
        if not t:
            continue
        cmd = t[0]
        if cmd == "uci":
            print("id name FakeEngine")
            print("option name Hash type spin default 16 min 1 max 1024")
            print("option name MoveOverhead type spin default 20 min 0 "
                  "max 5000")
            print("option name SyzygyPath type string default <empty>")
            print("uciok")
        elif cmd == "isready":
            print("readyok")
        elif cmd == "setoption" and a.setoption_log:
            with open(a.setoption_log, "a") as f:
                f.write(line)
        elif cmd == "position":
            if t[1] == "startpos":
                fen, rest = "startpos", t[2:]
            else:
                i = t.index("moves") if "moves" in t else len(t)
                fen, rest = " ".join(t[2:i]), t[i:]
            moves = rest[1:] if rest[:1] == ["moves"] else []
        elif cmd == "go":
            gos += 1
            if 0 <= a.crash_after < gos:
                os._exit(3)
            if a.delay:
                time.sleep(a.delay)
            legal = legal_moves(fen, moves)
            print("info depth 1 seldepth 1 score cp %d nodes 1 time 0 pv %s"
                  % (a.score, legal[0] if legal else ""))
            print("bestmove %s" % (legal[0] if legal else "0000"))
        elif cmd == "quit":
            break
        sys.stdout.flush()


if __name__ == "__main__":
    main()
