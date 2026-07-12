#!/usr/bin/env python3
"""Zimua - a UCI chess engine written in pure Python.

Implements the complete rules of chess (castling, en passant, promotion,
fifty-move rule, threefold repetition, insufficient material) with an
alpha-beta searcher (iterative deepening, transposition table, quiescence
search, null-move pruning, PVS, LMR, killer/history move ordering) and a
tapered PeSTO evaluation.

Run:  python main.py          (starts the UCI loop)

Thinking time can be set either with the standard UCI "go movetime <ms>"
command or by forcing a fixed number of seconds for every move:

    setoption name ThinkTime value 5
"""

import math
import time
import random
import threading

# ---------------------------------------------------------------------------
# Board representation (0x88)
#
# Squares are numbered 0..127; a square is on the board iff (sq & 0x88) == 0.
# a1 = 0, h1 = 7, a8 = 112, h8 = 119.  rank = sq >> 4, file = sq & 7.
# A piece is encoded as  type | (color << 3):  white pawn = 1, black pawn = 9.
# ---------------------------------------------------------------------------

WHITE, BLACK = 0, 1
EMPTY = 0
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6

WP, WN, WB, WR, WQ, WK = 1, 2, 3, 4, 5, 6
BP, BN, BB, BR, BQ, BK = 9, 10, 11, 12, 13, 14

PIECE_CHARS = {WP: "P", WN: "N", WB: "B", WR: "R", WQ: "Q", WK: "K",
               BP: "p", BN: "n", BB: "b", BR: "r", BQ: "q", BK: "k"}
CHAR_PIECES = {v: k for k, v in PIECE_CHARS.items()}
PROMO_CHARS = {KNIGHT: "n", BISHOP: "b", ROOK: "r", QUEEN: "q"}
CHAR_PROMOS = {v: k for k, v in PROMO_CHARS.items()}

KNIGHT_DELTAS = (33, 31, 18, 14, -33, -31, -18, -14)
KING_DELTAS = (16, -16, 1, -1, 17, 15, -17, -15)
BISHOP_DELTAS = (17, 15, -17, -15)
ROOK_DELTAS = (16, -16, 1, -1)

# Castling right bits.
CR_WK, CR_WQ, CR_BK, CR_BQ = 1, 2, 4, 8

# When a move touches one of these squares, the corresponding castling
# rights are cleared:  new_rights = rights & MASK[from] & MASK[to].
CASTLE_MASK = [15] * 128
CASTLE_MASK[0] = 15 ^ CR_WQ    # a1
CASTLE_MASK[4] = 15 ^ (CR_WK | CR_WQ)  # e1
CASTLE_MASK[7] = 15 ^ CR_WK    # h1
CASTLE_MASK[112] = 15 ^ CR_BQ  # a8
CASTLE_MASK[116] = 15 ^ (CR_BK | CR_BQ)  # e8
CASTLE_MASK[119] = 15 ^ CR_BK  # h8

# Move encoding: from | to << 7 | promo_type << 14 | flag << 17
FLAG_NORMAL, FLAG_DOUBLE, FLAG_EP, FLAG_CASTLE = 0, 1, 2, 3

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

VALID_SQUARES = [sq for sq in range(128) if not sq & 0x88]


def make_move_int(frm, to, promo=0, flag=0):
    return frm | (to << 7) | (promo << 14) | (flag << 17)


def square_from_name(name):
    return ((int(name[1]) - 1) << 4) | (ord(name[0]) - 97)


def square_name(sq):
    return chr(97 + (sq & 7)) + str((sq >> 4) + 1)


def move_to_uci(move):
    promo = (move >> 14) & 7
    s = square_name(move & 127) + square_name((move >> 7) & 127)
    if promo:
        s += PROMO_CHARS[promo]
    return s


# ---------------------------------------------------------------------------
# Zobrist hashing
# ---------------------------------------------------------------------------

_rng = random.Random(0x5EED_2026)
Z_PIECE = [[_rng.getrandbits(64) for _ in range(128)] for _ in range(16)]
Z_SIDE = _rng.getrandbits(64)
Z_CASTLE = [_rng.getrandbits(64) for _ in range(16)]
Z_EP = [_rng.getrandbits(64) for _ in range(8)]

# ---------------------------------------------------------------------------
# Evaluation tables (PeSTO: tapered midgame/endgame piece-square tables)
# Tables are listed from a8 (index 0) to h1 (index 63), white's perspective.
# ---------------------------------------------------------------------------

MG_VALUE = [0, 82, 337, 365, 477, 1025, 0]
EG_VALUE = [0, 94, 281, 297, 512, 936, 0]
PHASE_WEIGHT = [0, 0, 1, 1, 2, 4, 0]
TOTAL_PHASE = 24
SEE_VALUE = [0, 100, 320, 330, 500, 900, 20000]

MG_PST = [None, [  # pawn
    0, 0, 0, 0, 0, 0, 0, 0,
    98, 134, 61, 95, 68, 126, 34, -11,
    -6, 7, 26, 31, 65, 56, 25, -20,
    -14, 13, 6, 21, 23, 12, 17, -23,
    -27, -2, -5, 12, 17, 6, 10, -25,
    -26, -4, -4, -10, 3, 3, 33, -12,
    -35, -1, -20, -23, -15, 24, 38, -22,
    0, 0, 0, 0, 0, 0, 0, 0,
], [  # knight
    -167, -89, -34, -49, 61, -97, -15, -107,
    -73, -41, 72, 36, 23, 62, 7, -17,
    -47, 60, 37, 65, 84, 129, 73, 44,
    -9, 17, 19, 53, 37, 69, 18, 22,
    -13, 4, 16, 13, 28, 19, 21, -8,
    -23, -9, 12, 10, 19, 17, 25, -16,
    -29, -53, -12, -3, -1, 18, -14, -19,
    -105, -21, -58, -33, -17, -28, -19, -23,
], [  # bishop
    -29, 4, -82, -37, -25, -42, 7, -8,
    -26, 16, -18, -13, 30, 59, 18, -47,
    -16, 37, 43, 40, 35, 50, 37, -2,
    -4, 5, 19, 50, 37, 37, 7, -2,
    -6, 13, 13, 26, 34, 12, 10, 4,
    0, 15, 15, 15, 14, 27, 18, 10,
    4, 15, 16, 0, 7, 21, 33, 1,
    -33, -3, -14, -21, -13, -12, -39, -21,
], [  # rook
    32, 42, 32, 51, 63, 9, 31, 43,
    27, 32, 58, 62, 80, 67, 26, 44,
    -5, 19, 26, 36, 17, 45, 61, 16,
    -24, -11, 7, 26, 24, 35, -8, -20,
    -36, -26, -12, -1, 9, -7, 6, -23,
    -45, -25, -16, -17, 3, 0, -5, -33,
    -44, -16, -20, -9, -1, 11, -6, -71,
    -19, -13, 1, 17, 16, 7, -37, -26,
], [  # queen
    -28, 0, 29, 12, 59, 44, 43, 45,
    -24, -39, -5, 1, -16, 57, 28, 54,
    -13, -17, 7, 8, 29, 56, 47, 57,
    -27, -27, -16, -16, -1, 17, -2, 1,
    -9, -26, -9, -10, -2, -4, 3, -3,
    -14, 2, -11, -2, -5, 2, 14, 5,
    -35, -8, 11, 2, 8, 15, -3, 1,
    -1, -18, -9, 10, -15, -25, -31, -50,
], [  # king
    -65, 23, 16, -15, -56, -34, 2, 13,
    29, -1, -20, -7, -8, -4, -38, -29,
    -9, 24, 2, -16, -20, 6, 22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49, -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
    1, 7, -8, -64, -43, -16, 9, 8,
    -15, 36, 12, -54, 8, -28, 24, 14,
]]

EG_PST = [None, [  # pawn
    0, 0, 0, 0, 0, 0, 0, 0,
    178, 173, 158, 134, 147, 132, 165, 187,
    94, 100, 85, 67, 56, 53, 82, 84,
    32, 24, 13, 5, -2, 4, 17, 17,
    13, 9, -3, -7, -7, -8, 3, -1,
    4, 7, -6, 1, 0, -5, -1, -8,
    13, 8, 8, 10, 13, 0, 2, -7,
    0, 0, 0, 0, 0, 0, 0, 0,
], [  # knight
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25, -8, -25, -2, -9, -25, -24, -52,
    -24, -20, 10, 9, -1, -9, -19, -41,
    -17, 3, 22, 22, 22, 11, 8, -18,
    -18, -6, 16, 25, 16, 17, 4, -18,
    -23, -3, -1, 15, 10, -3, -20, -22,
    -42, -20, -10, -5, -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
], [  # bishop
    -14, -21, -11, -8, -7, -9, -17, -24,
    -8, -4, 7, -12, -3, -13, -4, -14,
    2, -8, 0, -1, -2, 6, 0, 4,
    -3, 9, 12, 9, 14, 10, 3, 2,
    -6, 3, 13, 19, 7, 10, -3, -9,
    -12, -3, 8, 10, 13, 3, -7, -15,
    -14, -18, -7, -1, 4, -9, -15, -27,
    -23, -9, -23, -5, -9, -16, -5, -17,
], [  # rook
    13, 10, 18, 15, 12, 12, 8, 5,
    11, 13, 13, 11, -3, 3, 8, 3,
    7, 7, 7, 5, 4, -3, -5, -3,
    4, 3, 13, 1, 2, 1, -1, 2,
    3, 5, 8, 4, -5, -6, -8, -11,
    -4, 0, -5, -1, -7, -12, -8, -16,
    -6, -6, 0, 2, -9, -9, -11, -3,
    -9, 2, 3, -1, -5, -13, 4, -20,
], [  # queen
    -9, 22, 22, 27, 27, 19, 10, 20,
    -17, 20, 32, 41, 58, 25, 30, 0,
    -20, 6, 9, 49, 47, 35, 19, 9,
    3, 22, 24, 45, 57, 40, 57, 36,
    -18, 28, 19, 47, 31, 34, 39, 23,
    -16, -27, 15, 6, 9, 17, 10, 5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43, -5, -32, -20, -41,
], [  # king
    -74, -35, -18, -18, -11, 15, 4, -17,
    -12, 17, 14, 17, 17, 38, 23, 11,
    10, 17, 23, 15, 20, 45, 44, 13,
    -8, 22, 24, 27, 26, 33, 26, 3,
    -18, -4, 21, 24, 27, 23, 9, -11,
    -19, -3, 11, 21, 23, 16, 7, -9,
    -27, -11, 4, 13, 14, 4, -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
]]

# --- pawn-structure evaluation data ---------------------------------------
# Pawn locations are tracked as 64-bit bitboards (bit = rank*8 + file) so
# passed-pawn detection is one mask test per pawn.

SQ64 = [((sq >> 4) << 3) | (sq & 7) for sq in range(128)]

# PASSED_W[i]: squares an enemy pawn must NOT occupy for a white pawn on
# 64-square index i to be passed (same + adjacent files, ranks ahead).
PASSED_W = [0] * 64
PASSED_B = [0] * 64
for _i in range(64):
    _f, _r = _i & 7, _i >> 3
    for _ff in (_f - 1, _f, _f + 1):
        if 0 <= _ff <= 7:
            for _rr in range(_r + 1, 8):
                PASSED_W[_i] |= 1 << ((_rr << 3) | _ff)
            for _rr in range(_r):
                PASSED_B[_i] |= 1 << ((_rr << 3) | _ff)

# Bonus by relative rank (0 = own back rank ... 7 = promotion rank).
# A 1.5x boost of these values was shipped as v1.5 on contaminated match
# data (concurrent-match scheduler bias) and measured -54 Elo when
# re-validated solo; v1.5 was pulled. These originals stand.
PASSED_MG = (0, 4, 8, 14, 25, 45, 80, 0)
PASSED_EG = (0, 12, 20, 32, 55, 90, 140, 0)


# Signed, per-piece, per-0x88-square score tables (material included).
# Positive for white pieces, negative for black.
MG_TABLE = [[0] * 128 for _ in range(16)]
EG_TABLE = [[0] * 128 for _ in range(16)]
for _ptype in range(1, 7):
    for _sq in VALID_SQUARES:
        _f, _r = _sq & 7, _sq >> 4
        _wi = (7 - _r) * 8 + _f
        _bi = _r * 8 + _f
        MG_TABLE[_ptype][_sq] = MG_VALUE[_ptype] + MG_PST[_ptype][_wi]
        EG_TABLE[_ptype][_sq] = EG_VALUE[_ptype] + EG_PST[_ptype][_wi]
        MG_TABLE[_ptype | 8][_sq] = -(MG_VALUE[_ptype] + MG_PST[_ptype][_bi])
        EG_TABLE[_ptype | 8][_sq] = -(EG_VALUE[_ptype] + EG_PST[_ptype][_bi])


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

class Position:
    def __init__(self, fen=START_FEN):
        self.set_fen(fen)

    def set_fen(self, fen):
        parts = fen.split()
        self.board = [EMPTY] * 128
        self.king_sq = [0, 0]
        self.counts = [0] * 16
        self.mg = 0
        self.eg = 0
        self.phase = 0

        self.wpawns = 0
        self.bpawns = 0

        rank, file = 7, 0
        for ch in parts[0]:
            if ch == "/":
                rank -= 1
                file = 0
            elif ch.isdigit():
                file += int(ch)
            else:
                piece = CHAR_PIECES[ch]
                sq = (rank << 4) | file
                self.board[sq] = piece
                self.counts[piece] += 1
                self.mg += MG_TABLE[piece][sq]
                self.eg += EG_TABLE[piece][sq]
                self.phase += PHASE_WEIGHT[piece & 7]
                if piece & 7 == KING:
                    self.king_sq[piece >> 3] = sq
                elif piece == WP:
                    self.wpawns |= 1 << SQ64[sq]
                elif piece == BP:
                    self.bpawns |= 1 << SQ64[sq]
                file += 1

        self.side = WHITE if len(parts) < 2 or parts[1] == "w" else BLACK
        self.castling = 0
        if len(parts) > 2 and parts[2] != "-":
            for ch in parts[2]:
                self.castling |= {"K": CR_WK, "Q": CR_WQ,
                                  "k": CR_BK, "q": CR_BQ}.get(ch, 0)
        self.ep = -1
        if len(parts) > 3 and parts[3] != "-":
            self.ep = square_from_name(parts[3])
        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove = int(parts[5]) if len(parts) > 5 else 1

        self.undo = []
        self.hash_history = []
        self.hash = self.compute_hash()

    def compute_hash(self):
        h = 0
        for sq in VALID_SQUARES:
            p = self.board[sq]
            if p:
                h ^= Z_PIECE[p][sq]
        if self.side == BLACK:
            h ^= Z_SIDE
        h ^= Z_CASTLE[self.castling]
        if self.ep >= 0:
            h ^= Z_EP[self.ep & 7]
        return h

    def to_fen(self):
        rows = []
        for rank in range(7, -1, -1):
            row, run = "", 0
            for file in range(8):
                p = self.board[(rank << 4) | file]
                if p:
                    if run:
                        row += str(run)
                        run = 0
                    row += PIECE_CHARS[p]
                else:
                    run += 1
            if run:
                row += str(run)
            rows.append(row)
        castle = "".join(c for c, bit in zip("KQkq", (CR_WK, CR_WQ, CR_BK, CR_BQ))
                         if self.castling & bit) or "-"
        ep = square_name(self.ep) if self.ep >= 0 else "-"
        return "%s %s %s %s %d %d" % ("/".join(rows), "wb"[self.side],
                                      castle, ep, self.halfmove, self.fullmove)

    # -- attacks ------------------------------------------------------------

    def attacked(self, sq, by):
        """Is square `sq` attacked by side `by`?"""
        board = self.board
        if by == WHITE:
            for d in (-15, -17):
                s = sq + d
                if not s & 0x88 and board[s] == WP:
                    return True
        else:
            for d in (15, 17):
                s = sq + d
                if not s & 0x88 and board[s] == BP:
                    return True
        knight = KNIGHT | (by << 3)
        for d in KNIGHT_DELTAS:
            s = sq + d
            if not s & 0x88 and board[s] == knight:
                return True
        king = KING | (by << 3)
        for d in KING_DELTAS:
            s = sq + d
            if not s & 0x88 and board[s] == king:
                return True
        for d in BISHOP_DELTAS:
            s = sq + d
            while not s & 0x88:
                p = board[s]
                if p:
                    if p >> 3 == by and (p & 7 == BISHOP or p & 7 == QUEEN):
                        return True
                    break
                s += d
        for d in ROOK_DELTAS:
            s = sq + d
            while not s & 0x88:
                p = board[s]
                if p:
                    if p >> 3 == by and (p & 7 == ROOK or p & 7 == QUEEN):
                        return True
                    break
                s += d
        return False

    def in_check(self):
        return self.attacked(self.king_sq[self.side], self.side ^ 1)

    # -- move generation (pseudo-legal) --------------------------------------

    def gen_moves(self, captures_only=False):
        moves = []
        add = moves.append
        board = self.board
        side = self.side
        ep = self.ep

        if side == WHITE:
            forward, start_rank, promo_rank = 16, 1, 7
            pawn_caps = (15, 17)
        else:
            forward, start_rank, promo_rank = -16, 6, 0
            pawn_caps = (-15, -17)

        for frm in VALID_SQUARES:
            piece = board[frm]
            if not piece or piece >> 3 != side:
                continue
            ptype = piece & 7

            if ptype == PAWN:
                to = frm + forward
                if not to & 0x88 and not board[to]:
                    if to >> 4 == promo_rank:
                        add(make_move_int(frm, to, QUEEN))
                        if not captures_only:
                            add(make_move_int(frm, to, KNIGHT))
                            add(make_move_int(frm, to, ROOK))
                            add(make_move_int(frm, to, BISHOP))
                    elif not captures_only:
                        add(make_move_int(frm, to))
                        if frm >> 4 == start_rank and not board[to + forward]:
                            add(make_move_int(frm, to + forward, 0, FLAG_DOUBLE))
                for d in pawn_caps:
                    to = frm + d
                    if to & 0x88:
                        continue
                    target = board[to]
                    if target and target >> 3 != side:
                        if to >> 4 == promo_rank:
                            add(make_move_int(frm, to, QUEEN))
                            add(make_move_int(frm, to, KNIGHT))
                            add(make_move_int(frm, to, ROOK))
                            add(make_move_int(frm, to, BISHOP))
                        else:
                            add(make_move_int(frm, to))
                    elif to == ep:
                        add(make_move_int(frm, to, 0, FLAG_EP))

            elif ptype == KNIGHT or ptype == KING:
                deltas = KNIGHT_DELTAS if ptype == KNIGHT else KING_DELTAS
                for d in deltas:
                    to = frm + d
                    if to & 0x88:
                        continue
                    target = board[to]
                    if not target:
                        if not captures_only:
                            add(make_move_int(frm, to))
                    elif target >> 3 != side:
                        add(make_move_int(frm, to))

            else:  # sliders
                if ptype == BISHOP:
                    deltas = BISHOP_DELTAS
                elif ptype == ROOK:
                    deltas = ROOK_DELTAS
                else:
                    deltas = KING_DELTAS  # queen: all 8 directions
                for d in deltas:
                    to = frm + d
                    while not to & 0x88:
                        target = board[to]
                        if not target:
                            if not captures_only:
                                add(make_move_int(frm, to))
                        else:
                            if target >> 3 != side:
                                add(make_move_int(frm, to))
                            break
                        to += d

        if not captures_only:
            enemy = side ^ 1
            if side == WHITE:
                if (self.castling & CR_WK and not board[5] and not board[6]
                        and not self.attacked(4, enemy)
                        and not self.attacked(5, enemy)
                        and not self.attacked(6, enemy)):
                    add(make_move_int(4, 6, 0, FLAG_CASTLE))
                if (self.castling & CR_WQ and not board[3] and not board[2]
                        and not board[1]
                        and not self.attacked(4, enemy)
                        and not self.attacked(3, enemy)
                        and not self.attacked(2, enemy)):
                    add(make_move_int(4, 2, 0, FLAG_CASTLE))
            else:
                if (self.castling & CR_BK and not board[117] and not board[118]
                        and not self.attacked(116, enemy)
                        and not self.attacked(117, enemy)
                        and not self.attacked(118, enemy)):
                    add(make_move_int(116, 118, 0, FLAG_CASTLE))
                if (self.castling & CR_BQ and not board[115] and not board[114]
                        and not board[113]
                        and not self.attacked(116, enemy)
                        and not self.attacked(115, enemy)
                        and not self.attacked(114, enemy)):
                    add(make_move_int(116, 114, 0, FLAG_CASTLE))

        return moves

    def gen_legal(self):
        legal = []
        for m in self.gen_moves():
            self.make(m)
            if not self.attacked(self.king_sq[self.side ^ 1], self.side):
                legal.append(m)
            self.unmake()
        return legal

    def has_legal_move(self):
        for m in self.gen_moves():
            self.make(m)
            ok = not self.attacked(self.king_sq[self.side ^ 1], self.side)
            self.unmake()
            if ok:
                return True
        return False

    # -- make / unmake --------------------------------------------------------

    def make(self, move):
        frm = move & 127
        to = (move >> 7) & 127
        promo = (move >> 14) & 7
        flag = move >> 17

        board = self.board
        color = self.side
        piece = board[frm]
        captured = board[to]
        h = self.hash

        self.undo.append((move, captured, self.castling, self.ep,
                          self.halfmove, h, self.mg, self.eg, self.phase,
                          self.wpawns, self.bpawns))
        self.hash_history.append(h)

        h ^= Z_SIDE
        h ^= Z_CASTLE[self.castling]
        if self.ep >= 0:
            h ^= Z_EP[self.ep & 7]

        board[frm] = EMPTY
        h ^= Z_PIECE[piece][frm]
        self.mg -= MG_TABLE[piece][frm]
        self.eg -= EG_TABLE[piece][frm]

        if captured:
            h ^= Z_PIECE[captured][to]
            self.mg -= MG_TABLE[captured][to]
            self.eg -= EG_TABLE[captured][to]
            self.phase -= PHASE_WEIGHT[captured & 7]
            self.counts[captured] -= 1
            if captured == WP:
                self.wpawns &= ~(1 << SQ64[to])
            elif captured == BP:
                self.bpawns &= ~(1 << SQ64[to])

        if piece & 7 == PAWN:
            if color == WHITE:
                self.wpawns &= ~(1 << SQ64[frm])
                if not promo:
                    self.wpawns |= 1 << SQ64[to]
            else:
                self.bpawns &= ~(1 << SQ64[frm])
                if not promo:
                    self.bpawns |= 1 << SQ64[to]

        if promo:
            new_piece = promo | (color << 3)
            self.counts[piece] -= 1
            self.counts[new_piece] += 1
            self.phase += PHASE_WEIGHT[promo]
        else:
            new_piece = piece
        board[to] = new_piece
        h ^= Z_PIECE[new_piece][to]
        self.mg += MG_TABLE[new_piece][to]
        self.eg += EG_TABLE[new_piece][to]

        self.ep = -1
        if flag == FLAG_DOUBLE:
            self.ep = (frm + to) >> 1
            h ^= Z_EP[self.ep & 7]
        elif flag == FLAG_EP:
            cap_sq = to - 16 if color == WHITE else to + 16
            cap_piece = board[cap_sq]
            board[cap_sq] = EMPTY
            h ^= Z_PIECE[cap_piece][cap_sq]
            self.mg -= MG_TABLE[cap_piece][cap_sq]
            self.eg -= EG_TABLE[cap_piece][cap_sq]
            self.counts[cap_piece] -= 1
            if color == WHITE:
                self.bpawns &= ~(1 << SQ64[cap_sq])
            else:
                self.wpawns &= ~(1 << SQ64[cap_sq])
        elif flag == FLAG_CASTLE:
            if to == frm + 2:
                r_frm, r_to = frm + 3, frm + 1
            else:
                r_frm, r_to = frm - 4, frm - 1
            rook = board[r_frm]
            board[r_frm] = EMPTY
            board[r_to] = rook
            h ^= Z_PIECE[rook][r_frm] ^ Z_PIECE[rook][r_to]
            self.mg += MG_TABLE[rook][r_to] - MG_TABLE[rook][r_frm]
            self.eg += EG_TABLE[rook][r_to] - EG_TABLE[rook][r_frm]

        if piece & 7 == KING:
            self.king_sq[color] = to

        self.castling &= CASTLE_MASK[frm] & CASTLE_MASK[to]
        h ^= Z_CASTLE[self.castling]

        if piece & 7 == PAWN or captured or flag == FLAG_EP:
            self.halfmove = 0
        else:
            self.halfmove += 1
        if color == BLACK:
            self.fullmove += 1
        self.side = color ^ 1
        self.hash = h

    def unmake(self):
        (move, captured, castling, ep, halfmove,
         h, mg, eg, phase, wpawns, bpawns) = self.undo.pop()
        self.hash_history.pop()
        self.hash = h
        self.castling = castling
        self.ep = ep
        self.halfmove = halfmove
        self.mg = mg
        self.eg = eg
        self.phase = phase
        self.wpawns = wpawns
        self.bpawns = bpawns
        self.side ^= 1
        color = self.side
        if color == BLACK:
            self.fullmove -= 1

        frm = move & 127
        to = (move >> 7) & 127
        promo = (move >> 14) & 7
        flag = move >> 17

        board = self.board
        piece = board[to]
        if promo:
            self.counts[piece] -= 1
            piece = PAWN | (color << 3)
            self.counts[piece] += 1
        board[frm] = piece
        board[to] = captured
        if captured:
            self.counts[captured] += 1

        if flag == FLAG_EP:
            cap_sq = to - 16 if color == WHITE else to + 16
            cap_piece = PAWN | ((color ^ 1) << 3)
            board[cap_sq] = cap_piece
            self.counts[cap_piece] += 1
        elif flag == FLAG_CASTLE:
            if to == frm + 2:
                r_frm, r_to = frm + 3, frm + 1
            else:
                r_frm, r_to = frm - 4, frm - 1
            board[r_frm] = board[r_to]
            board[r_to] = EMPTY

        if piece & 7 == KING:
            self.king_sq[color] = frm

    def make_null(self):
        self.undo.append((0, 0, self.castling, self.ep,
                          self.halfmove, self.hash, self.mg, self.eg,
                          self.phase, self.wpawns, self.bpawns))
        self.hash_history.append(self.hash)
        h = self.hash ^ Z_SIDE
        if self.ep >= 0:
            h ^= Z_EP[self.ep & 7]
        self.ep = -1
        self.halfmove += 1
        self.side ^= 1
        self.hash = h

    def unmake_null(self):
        (_, _, self.castling, self.ep, self.halfmove,
         self.hash, self.mg, self.eg, self.phase,
         self.wpawns, self.bpawns) = self.undo.pop()
        self.hash_history.pop()
        self.side ^= 1

    # -- draw detection --------------------------------------------------------

    def is_repetition(self):
        """Has the current position occurred before (within the reversible
        move window)?  Treats a single prior occurrence as a repetition,
        which is the standard conservative choice inside a search."""
        h = self.hash
        hist = self.hash_history
        n = len(hist)
        stop = max(0, n - self.halfmove)
        for i in range(n - 2, stop - 1, -2):
            if hist[i] == h:
                return True
        return False

    def is_threefold(self):
        """Strict threefold repetition of the current position."""
        h = self.hash
        count = 1
        hist = self.hash_history
        n = len(hist)
        stop = max(0, n - self.halfmove)
        for i in range(n - 2, stop - 1, -2):
            if hist[i] == h:
                count += 1
                if count >= 3:
                    return True
        return False

    def insufficient_material(self):
        c = self.counts
        if c[WP] or c[BP] or c[WR] or c[BR] or c[WQ] or c[BQ]:
            return False
        return c[WN] + c[WB] + c[BN] + c[BB] <= 1

    def pawn_structure(self):
        """Pawn-structure evaluation (passed pawns), returned as (mg, eg)
        from white's perspective. (Isolated/doubled penalties were tried —
        E3 — and measured about -18 Elo at these magnitudes; retune before
        reintroducing.)"""
        mg = eg = 0
        wp_all = self.wpawns
        bp_all = self.bpawns
        p = wp_all
        while p:
            lsb = p & -p
            p ^= lsb
            idx = lsb.bit_length() - 1
            if not bp_all & PASSED_W[idx]:
                r = idx >> 3
                mg += PASSED_MG[r]
                eg += PASSED_EG[r]
        p = bp_all
        while p:
            lsb = p & -p
            p ^= lsb
            idx = lsb.bit_length() - 1
            if not wp_all & PASSED_B[idx]:
                r = 7 - (idx >> 3)
                mg -= PASSED_MG[r]
                eg -= PASSED_EG[r]
        return mg, eg

    def evaluate(self):
        """Static evaluation from the side to move's perspective.

        Note: a pawn-shield king-safety term shipped in v1.2 (+30 vs v1.1)
        but was found to be worth about -104 Elo in the post-aspiration
        configuration (two independent 300-game solo matches) and was
        removed in v1.6. King safety in any form remains an open problem
        for this engine."""
        pmg, peg = self.pawn_structure()
        mg = self.mg + pmg
        eg = self.eg + peg
        phase = self.phase if self.phase < TOTAL_PHASE else TOTAL_PHASE
        blended = mg * phase + eg * (TOTAL_PHASE - phase)
        # Truncate toward zero so mirrored positions evaluate symmetrically
        # (floor division would skew negative scores by one).
        score = blended // TOTAL_PHASE if blended >= 0 \
            else -(-blended // TOTAL_PHASE)
        return (score if self.side == WHITE else -score) + 10  # tempo

    def display(self):
        lines = ["  +-----------------+"]
        for rank in range(7, -1, -1):
            row = ["%d |" % (rank + 1)]
            for file in range(8):
                p = self.board[(rank << 4) | file]
                row.append(PIECE_CHARS.get(p, "."))
            row.append("|")
            lines.append(" ".join(row))
        lines.append("  +-----------------+")
        lines.append("    a b c d e f g h")
        lines.append("FEN: " + self.to_fen())
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Perft (move generator verification)
# ---------------------------------------------------------------------------

def perft(pos, depth):
    if depth == 0:
        return 1
    nodes = 0
    for m in pos.gen_moves():
        pos.make(m)
        if not pos.attacked(pos.king_sq[pos.side ^ 1], pos.side):
            nodes += perft(pos, depth - 1)
        pos.unmake()
    return nodes


def perft_divide(pos, depth):
    total = 0
    for m in sorted(pos.gen_legal(), key=move_to_uci):
        pos.make(m)
        n = perft(pos, depth - 1) if depth > 1 else 1
        pos.unmake()
        total += n
        print("%s: %d" % (move_to_uci(m), n), flush=True)
    print("total: %d" % total, flush=True)
    return total


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

MATE = 100000
MATE_BOUND = MATE - 1000
INF = 1000000
MAX_PLY = 64

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2

ASPIRATION_WINDOW = 40  # initial half-width of the root search window (cp)

# Late-move reductions, precomputed: log(depth) * log(move#) / 2.25.
# Smoother than the old 1-after-4 / 2-after-12 step function: mild early,
# progressively deeper late in the move list and at higher depths.
LMR_TABLE = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _m in range(1, 64):
        LMR_TABLE[_d][_m] = int(0.5 + math.log(_d) * math.log(_m) / 2.25)


class TimeUp(Exception):
    pass


class Searcher:
    # Rough bytes per TT entry (int key + tuple value + dict overhead),
    # used to size the table from the UCI Hash option.
    TT_ENTRY_BYTES = 150

    def __init__(self):
        self.tt = {}
        self.tt_limit = 512 * 1024 * 1024 // self.TT_ENTRY_BYTES
        self.stop = False
        self.nodes = 0
        self.seldepth = 0
        self.deadline = None
        self.node_limit = None
        self.killers = [[0, 0] for _ in range(MAX_PLY + 2)]
        self.history = [[0] * 16384, [0] * 16384]

    def new_game(self):
        self.tt.clear()
        self.history = [[0] * 16384, [0] * 16384]

    def check_limits(self):
        if self.stop:
            raise TimeUp()
        if self.deadline is not None and time.time() >= self.deadline:
            raise TimeUp()
        if self.node_limit is not None and self.nodes >= self.node_limit:
            raise TimeUp()

    def qsearch(self, pos, alpha, beta, ply):
        self.nodes += 1
        if self.nodes & 1023 == 0:
            self.check_limits()
        if ply > self.seldepth:
            self.seldepth = ply
        if ply >= MAX_PLY:
            return pos.evaluate()

        stand_pat = pos.evaluate()
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

        board = pos.board
        moves = pos.gen_moves(captures_only=True)
        scored = []
        for m in moves:
            victim = board[(m >> 7) & 127] & 7
            attacker = board[m & 127] & 7
            promo = (m >> 14) & 7
            key = SEE_VALUE[victim] * 16 - SEE_VALUE[attacker]
            if promo:
                key += SEE_VALUE[promo] * 16
            scored.append((key, m))
        scored.sort(reverse=True)

        best = stand_pat
        for _, m in scored:
            # Delta pruning: skip captures that cannot possibly raise alpha.
            victim = board[(m >> 7) & 127] & 7
            promo = (m >> 14) & 7
            gain = SEE_VALUE[victim] + (SEE_VALUE[promo] if promo else 0)
            if stand_pat + gain + 200 <= alpha:
                continue
            pos.make(m)
            if pos.attacked(pos.king_sq[pos.side ^ 1], pos.side):
                pos.unmake()
                continue
            score = -self.qsearch(pos, -beta, -alpha, ply + 1)
            pos.unmake()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    def negamax(self, pos, depth, alpha, beta, ply, allow_null):
        self.nodes += 1
        if self.nodes & 1023 == 0:
            self.check_limits()

        in_check = pos.in_check()

        if ply > 0:
            if pos.insufficient_material() or pos.is_repetition():
                return 0
            if pos.halfmove >= 100:
                if not in_check or pos.has_legal_move():
                    return 0
            if ply >= MAX_PLY:
                return pos.evaluate()
            # Mate distance pruning.
            alpha = max(alpha, -MATE + ply)
            beta = min(beta, MATE - ply - 1)
            if alpha >= beta:
                return alpha

        if in_check:
            depth += 1

        if depth <= 0:
            self.nodes -= 1  # counted again in qsearch
            return self.qsearch(pos, alpha, beta, ply)

        h = pos.hash
        tt_move = 0
        entry = self.tt.get(h)
        if entry is not None:
            e_depth, e_flag, e_score, e_move = entry
            tt_move = e_move
            if e_depth >= depth and ply > 0:
                score = e_score
                if score > MATE_BOUND:
                    score -= ply
                elif score < -MATE_BOUND:
                    score += ply
                if e_flag == TT_EXACT:
                    return score
                if e_flag == TT_LOWER and score >= beta:
                    return score
                if e_flag == TT_UPPER and score <= alpha:
                    return score

        # Reverse futility pruning (third attempt — see ROADMAP S1+S2).
        # The earlier failures needed an eval that was fast AND accurate;
        # since the pawn score became incremental, the full evaluate() is
        # pure arithmetic, so pruning decisions use the real eval for free.
        # Non-PV nodes only (zero-width window), low depth, not in check.
        static = None
        if (not in_check and ply > 0 and beta - alpha == 1
                and beta < MATE_BOUND and alpha > -MATE_BOUND):
            if depth <= 3:
                static = pos.evaluate()
                if static - 100 * depth >= beta:
                    return static

        # Null-move pruning.
        if (allow_null and not in_check and depth >= 3 and ply > 0
                and pos.phase > 0 and beta < MATE_BOUND):
            pos.make_null()
            score = -self.negamax(pos, depth - 3, -beta, -beta + 1,
                                  ply + 1, False)
            pos.unmake_null()
            if score >= beta:
                return beta

        board = pos.board
        killers = self.killers[ply]
        hist = self.history[pos.side]
        moves = pos.gen_moves()
        scored = []
        for m in moves:
            if m == tt_move:
                key = 1 << 30
            else:
                to = (m >> 7) & 127
                victim = board[to] & 7
                flag = m >> 17
                if victim or flag == FLAG_EP:
                    v = SEE_VALUE[victim] if victim else 100
                    key = (1 << 24) + v * 16 - SEE_VALUE[board[m & 127] & 7]
                elif (m >> 14) & 7:
                    key = 1 << 23
                elif m == killers[0]:
                    key = (1 << 22) + 1
                elif m == killers[1]:
                    key = 1 << 22
                else:
                    key = hist[(m & 127) << 7 | to]
            scored.append((key, m))
        scored.sort(reverse=True)

        # Frontier futility: at depth 1-2 on a non-PV node with the static
        # eval hopelessly below alpha, quiet moves cannot raise it.
        futile = False
        if (depth <= 2 and not in_check and ply > 0 and beta - alpha == 1
                and -MATE_BOUND < alpha < MATE_BOUND):
            if static is None:
                static = pos.evaluate()
            futile = static + 130 * depth <= alpha

        alpha_orig = alpha
        best = -INF
        best_move = 0
        legal = 0

        for _, m in scored:
            pos.make(m)
            if pos.attacked(pos.king_sq[pos.side ^ 1], pos.side):
                pos.unmake()
                continue
            legal += 1

            to = (m >> 7) & 127
            is_quiet = (not (m >> 17) == FLAG_EP and not (m >> 14) & 7
                        and not self.undo_captured(pos))

            # Skip futile quiets once one legal move has been searched
            # (so mate/stalemate detection stays exact).
            if futile and is_quiet and legal > 1:
                pos.unmake()
                continue

            if legal == 1:
                score = -self.negamax(pos, depth - 1, -beta, -alpha,
                                      ply + 1, True)
            else:
                # Late move reduction for quiet moves.
                reduction = 0
                if (depth >= 3 and legal > 3 and is_quiet and not in_check):
                    reduction = LMR_TABLE[depth if depth < 64 else 63][
                        legal if legal < 64 else 63]
                    if reduction:
                        # Quiets with a strong history record are reduced one
                        # less: the ordering signal has earned some trust.
                        if hist[(m & 127) << 7 | to] > 2048:
                            reduction -= 1
                        if reduction >= depth:
                            reduction = depth - 1
                score = -self.negamax(pos, depth - 1 - reduction,
                                      -alpha - 1, -alpha, ply + 1, True)
                if score > alpha:
                    score = -self.negamax(pos, depth - 1, -beta, -alpha,
                                          ply + 1, True)
            pos.unmake()

            if score > best:
                best = score
                best_move = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if is_quiet:
                            if killers[0] != m:
                                killers[1] = killers[0]
                                killers[0] = m
                            idx = (m & 127) << 7 | to
                            hist[idx] += depth * depth
                            if hist[idx] > (1 << 21):
                                for i in range(16384):
                                    hist[i] >>= 1
                        break

        if legal == 0:
            return -MATE + ply if in_check else 0

        store = best
        if store > MATE_BOUND:
            store += ply
        elif store < -MATE_BOUND:
            store -= ply
        if best >= beta:
            flag = TT_LOWER
        elif best <= alpha_orig:
            flag = TT_UPPER
        else:
            flag = TT_EXACT
        if len(self.tt) >= self.tt_limit:
            self.tt.clear()
        self.tt[h] = (depth, flag, store, best_move)
        return best

    @staticmethod
    def undo_captured(pos):
        """Did the most recent move on the undo stack capture a piece?"""
        return pos.undo[-1][1]

    def _root_search(self, pos, legal, depth, alpha, beta):
        """One pass over the root moves with the given window (PVS).
        Returns (best_move, best_score) for this pass."""
        iter_best = 0
        iter_score = -INF
        for i, m in enumerate(legal):
            pos.make(m)
            if i == 0:
                score = -self.negamax(pos, depth - 1, -beta, -alpha, 1, True)
            else:
                score = -self.negamax(pos, depth - 1, -alpha - 1, -alpha,
                                      1, True)
                if score > alpha:
                    score = -self.negamax(pos, depth - 1, -beta, -alpha,
                                          1, True)
            pos.unmake()
            if score > iter_score:
                iter_score = score
                iter_best = m
            if score > alpha:
                alpha = score
        return iter_best, iter_score

    def pv_line(self, pos, first_move, max_len):
        """Reconstruct the principal variation by walking the TT."""
        line = [first_move]
        pos.make(first_move)
        seen = {pos.hash}
        made = 1
        while len(line) < max_len:
            entry = self.tt.get(pos.hash)
            if entry is None or not entry[3]:
                break
            move = entry[3]
            if move not in pos.gen_legal():
                break
            line.append(move)
            pos.make(move)
            made += 1
            if pos.hash in seen:
                break
            seen.add(pos.hash)
        for _ in range(made):
            pos.unmake()
        return line

    def search(self, pos, max_depth=MAX_PLY, time_limit=None, node_limit=None,
               info=True):
        """Iterative deepening search.  Returns (best_move, score)."""
        self.stop = False
        self.nodes = 0
        self.seldepth = 0
        self.node_limit = node_limit
        start = time.time()
        self.deadline = start + time_limit if time_limit is not None else None
        self.killers = [[0, 0] for _ in range(MAX_PLY + 2)]

        legal = pos.gen_legal()
        if not legal:
            return 0, (-MATE if pos.in_check() else 0)

        best_move = legal[0]
        best_score = -INF
        board = pos.board

        for depth in range(1, max_depth + 1):
            # Order root moves: previous best first, then captures.
            def root_key(m, prev=best_move):
                if m == prev:
                    return 1 << 30
                victim = board[(m >> 7) & 127] & 7
                if victim:
                    return (1 << 20) + SEE_VALUE[victim]
                return 0
            legal.sort(key=root_key, reverse=True)

            # Aspiration window: expect the score near the previous
            # iteration's; on a fail, reopen that side fully and re-search.
            if depth >= 4 and abs(best_score) < MATE_BOUND:
                alpha = best_score - ASPIRATION_WINDOW
                beta = best_score + ASPIRATION_WINDOW
            else:
                alpha, beta = -INF, INF

            try:
                while True:
                    iter_best, iter_score = self._root_search(
                        pos, legal, depth, alpha, beta)
                    if iter_score <= alpha:
                        alpha = -INF     # fail low
                    elif iter_score >= beta:
                        beta = INF       # fail high
                    else:
                        break
            except TimeUp:
                # Discard the partial iteration; keep the last full result.
                break

            best_move = iter_best
            best_score = iter_score
            elapsed = time.time() - start

            if info:
                if abs(best_score) > MATE_BOUND:
                    mate_in = (MATE - abs(best_score) + 1) // 2
                    score_str = "score mate %d" % (mate_in if best_score > 0
                                                   else -mate_in)
                else:
                    score_str = "score cp %d" % best_score
                pv = self.pv_line(pos, best_move, depth)
                print("info depth %d seldepth %d %s nodes %d nps %d "
                      "hashfull %d time %d pv %s" % (
                          depth, max(self.seldepth, depth), score_str,
                          self.nodes,
                          int(self.nodes / max(elapsed, 0.001)),
                          min(1000, len(self.tt) * 1000 // self.tt_limit),
                          int(elapsed * 1000),
                          " ".join(move_to_uci(m) for m in pv)), flush=True)

            # A forced mate found: no point searching deeper.
            if abs(best_score) > MATE_BOUND:
                break
            # Don't start an iteration we almost certainly can't finish.
            if time_limit is not None and elapsed > time_limit * 0.5:
                break
            if len(legal) == 1 and time_limit is not None:
                break

        return best_move, best_score


# ---------------------------------------------------------------------------
# UCI protocol
# ---------------------------------------------------------------------------

VERSION = "1.7-dev"
ENGINE_NAME = "Zimua " + VERSION
ENGINE_AUTHOR = "Dominic Plouffe"


class UCIEngine:
    def __init__(self):
        self.pos = Position()
        self.searcher = Searcher()
        self.search_thread = None
        self.think_time = 0        # ThinkTime option (seconds); 0 = disabled
        self.move_overhead = 0.05  # seconds reserved for I/O latency

    # -- time management -------------------------------------------------------

    def allocate_time(self, params):
        """Return the time limit in seconds for this search, or None."""
        if params.get("infinite"):
            return None
        if self.think_time > 0:
            return self.think_time
        if "movetime" in params:
            return max(0.05, params["movetime"] / 1000.0 - self.move_overhead)

        my_time = params.get("wtime" if self.pos.side == WHITE else "btime")
        my_inc = params.get("winc" if self.pos.side == WHITE else "binc", 0)
        if my_time is not None:
            remaining = my_time / 1000.0
            inc = my_inc / 1000.0
            movestogo = params.get("movestogo", 30)
            limit = remaining / max(movestogo, 1) + inc * 0.75
            limit = min(limit, remaining * 0.5)
            return max(0.05, limit - self.move_overhead)

        if "depth" in params or "nodes" in params:
            return None
        return 5.0  # bare "go"

    # -- command handlers --------------------------------------------------------

    def cmd_uci(self):
        print("id name %s" % ENGINE_NAME, flush=True)
        print("id author %s" % ENGINE_AUTHOR, flush=True)
        print("option name Hash type spin default 512 min 1 max 4096",
              flush=True)
        print("option name ThinkTime type spin default 0 min 0 max 3600",
              flush=True)
        print("option name MoveOverhead type spin default 50 min 0 max 5000",
              flush=True)
        print("uciok", flush=True)

    def cmd_setoption(self, tokens):
        # setoption name <id> [value <x>]
        try:
            name_idx = tokens.index("name") + 1
            value_idx = tokens.index("value") if "value" in tokens else len(tokens)
            name = " ".join(tokens[name_idx:value_idx]).lower()
            value = " ".join(tokens[value_idx + 1:]) if "value" in tokens else ""
            if name == "thinktime":
                self.think_time = max(0, int(value))
            elif name == "moveoverhead":
                self.move_overhead = max(0, int(value)) / 1000.0
            elif name == "hash":
                mb = min(4096, max(1, int(value)))
                self.searcher.tt_limit = \
                    mb * 1024 * 1024 // Searcher.TT_ENTRY_BYTES
                self.searcher.tt.clear()
        except (ValueError, IndexError):
            pass

    def cmd_position(self, tokens):
        moves_idx = tokens.index("moves") if "moves" in tokens else len(tokens)
        if tokens and tokens[0] == "startpos":
            self.pos.set_fen(START_FEN)
        elif tokens and tokens[0] == "fen":
            fen = " ".join(tokens[1:moves_idx])
            self.pos.set_fen(fen)
        for mv in tokens[moves_idx + 1:]:
            self.apply_uci_move(mv)

    def apply_uci_move(self, mv):
        frm = square_from_name(mv[0:2])
        to = square_from_name(mv[2:4])
        promo = CHAR_PROMOS.get(mv[4], 0) if len(mv) > 4 else 0
        for m in self.pos.gen_legal():
            if (m & 127) == frm and ((m >> 7) & 127) == to \
                    and ((m >> 14) & 7) == promo:
                self.pos.make(m)
                return
        print("info string illegal move: %s" % mv, flush=True)

    def cmd_go(self, tokens):
        params = {}
        i = 0
        while i < len(tokens):
            t = tokens[i]
            if t in ("wtime", "btime", "winc", "binc", "movestogo",
                     "depth", "nodes", "movetime", "mate"):
                try:
                    params[t] = int(tokens[i + 1])
                except (IndexError, ValueError):
                    pass
                i += 2
            elif t == "infinite":
                params["infinite"] = True
                i += 1
            else:
                i += 1

        self.wait_for_search()
        time_limit = self.allocate_time(params)
        max_depth = params.get("depth", MAX_PLY)
        node_limit = params.get("nodes")

        def run():
            try:
                move, _ = self.searcher.search(
                    self.pos, max_depth=max_depth,
                    time_limit=time_limit, node_limit=node_limit)
            except Exception as exc:  # never die silently mid-game
                print("info string search error: %s" % exc, flush=True)
                legal = self.pos.gen_legal()
                move = legal[0] if legal else 0
            if move:
                print("bestmove %s" % move_to_uci(move), flush=True)
            else:
                print("bestmove 0000", flush=True)

        self.search_thread = threading.Thread(target=run, daemon=True)
        self.search_thread.start()

    def wait_for_search(self):
        if self.search_thread is not None and self.search_thread.is_alive():
            self.searcher.stop = True
            self.search_thread.join()
        self.search_thread = None

    def loop(self):
        while True:
            try:
                line = input()
            except EOFError:
                break
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            cmd, args = tokens[0], tokens[1:]

            try:
                if cmd == "uci":
                    self.cmd_uci()
                elif cmd == "isready":
                    print("readyok", flush=True)
                elif cmd == "setoption":
                    self.cmd_setoption(args)
                elif cmd == "ucinewgame":
                    self.wait_for_search()
                    self.searcher.new_game()
                    self.pos.set_fen(START_FEN)
                elif cmd == "position":
                    self.wait_for_search()
                    self.cmd_position(args)
                elif cmd == "go":
                    self.cmd_go(args)
                elif cmd == "stop":
                    self.wait_for_search()
                elif cmd == "quit":
                    self.searcher.stop = True
                    break
                # -- non-UCI conveniences for debugging --
                elif cmd == "d":
                    print(self.pos.display(), flush=True)
                elif cmd == "perft" and args:
                    t0 = time.time()
                    n = perft_divide(self.pos, int(args[0]))
                    dt = time.time() - t0
                    print("info string perft(%s) = %d in %.2fs (%d nps)" % (
                        args[0], n, dt, int(n / max(dt, 0.001))), flush=True)
                elif cmd == "eval":
                    print("info string static eval (side to move): %d cp"
                          % self.pos.evaluate(), flush=True)
            except Exception as exc:
                print("info string error: %s" % exc, flush=True)


def main():
    UCIEngine().loop()


if __name__ == "__main__":
    main()
