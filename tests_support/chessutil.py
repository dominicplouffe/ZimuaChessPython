"""legal_moves(fen, moves): legal UCI moves after `moves` from `fen`.
Uses python-chess when installed, else Zimua's own move generator (no
search, so it is cheap)."""

import os
import sys

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

try:
    import chess
except ImportError:
    chess = None
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    import main as _zimua

BACKEND = "python-chess" if chess else "zimua-movegen"


def legal_moves(fen, moves):
    if fen in (None, "startpos"):
        fen = START_FEN
    if chess:
        board = chess.Board(fen)
        for m in moves:
            board.push_uci(m)
        return [mv.uci() for mv in board.legal_moves]
    pos = _zimua.Position(fen)
    for m in moves:
        for lm in pos.gen_legal():
            if _zimua.move_to_uci(lm) == m:
                pos.make(lm)
                break
        else:
            raise ValueError("illegal move %s" % m)
    return [_zimua.move_to_uci(m) for m in pos.gen_legal()]
