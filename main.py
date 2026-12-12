#!/usr/bin/env python3
"""Zimua - a UCI chess engine written in pure Python.

Implements the complete rules of chess (castling, en passant, promotion,
fifty-move rule, threefold repetition, insufficient material) with an
alpha-beta searcher (iterative deepening, transposition table, quiescence
search, null-move pruning, PVS, LMR, killer/history move ordering) and an
NNUE evaluation (quantized efficiently-updatable network, loaded from
nnue/zimua.nnue with the standard library), falling back to a tapered
PeSTO hand-crafted evaluation when no network is available.  Optional
Syzygy endgame tablebase probing (UCI option SyzygyPath) uses python-chess
at run time when enabled; with it unset the engine has no dependencies.

Run:  python main.py          (starts the UCI loop)

Thinking time can be set either with the standard UCI "go movetime <ms>"
command or by forcing a fixed number of seconds for every move:

    setoption name ThinkTime value 5
"""

import os
import platform
import re
import sys
import struct
import time
import random
import threading
from array import array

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
# NNUE evaluation (efficiently updatable neural network)
#
# Network (the "ZNN1"/"ZNN2"/"ZNN3" contract shared with nnue/train.py):
#   768 binary inputs per perspective -> shared feature transformer (H)
#   -> [CReLU(us) ++ CReLU(them)] (2H) -> 1 output, side-to-move relative.
#   ZNN2 nets have B output buckets (B separate 2H->1 output layers); the
#   bucket is chosen by material: n = pieces on the board incl. both kings,
#   bucket = min((n - 2) // 4, B - 1).  ZNN1 is the B = 1 case.
#   Feature index, white perspective: (rel_color*6 + pt)*64 + sq64 where
#   rel_color = 0 for white pieces; black perspective: rel_color = 0 for
#   black pieces and the square is flipped vertically (sq64 ^ 56).
#   pt: pawn=0 .. king=5; sq64 = rank*8 + file (a1 = 0).
#   ZNN3 nets add king buckets (HalfKA-style): for perspective p, ksq = p's
#   own king square in p's relative coordinates; m = mirror and
#   (ksq & 7) >= 4; x = 7 if m else 0; kb = king_bucket_table[ksq ^ x];
#   feature = kb*768 + (rel_color*6 + pt)*64 + (sq_rel ^ x).  ZNN1/ZNN2
#   are KB = 1, mirror = 0.
#
# Quantized integer inference:  acc = ft_bias_q + sum(ft_weight_q rows),
#   s = sum(clamp(acc, 0, QA) * out_w) over us then them + out_bias_q,
#   eval_cp = s * SCALE / (QA * QB), truncated toward zero.
#
# File layout (little-endian):
#   ZNN1: b"ZNN1", int32 H, int16[768*H] ft weights (feature-major),
#         int16[H] ft bias, int16[2H] out weights (us, them), int32 out bias.
#   ZNN2: b"ZNN2", int32 H, int32 B, int16[768*H] ft weights, int16[H] ft
#         bias, int16[B*2H] out weights (bucket b at [b*2H, (b+1)*2H), us
#         then them), int32[B] out biases.
#   ZNN3: b"ZNN3", int32 H, int32 B, int32 KB, uint8 mirror,
#         uint8[64] king_bucket_table, int16[KB*768*H] ft weights, then
#         as ZNN2 (ft bias, B*2H out weights, int32[B] out biases).
#
# Each Position keeps two accumulators (acc_w, acc_b: lists of H ints),
# updated incrementally by make(); every update builds NEW lists so the old
# ones can sit in the undo tuple and be restored by unmake() for free.  It
# also keeps the piece count (npieces) used to pick the output bucket.
# For ZNN3 nets each perspective also has a current row table (nn_w /
# nn_b, chosen by its king's square); a king move that changes it rebuilds
# that perspective's accumulator from scratch (lazily: the accumulator is
# None until the position is evaluated or a move is made from it).
# ---------------------------------------------------------------------------

NNUE_MAGIC = b"ZNN1"
NNUE_MAGIC2 = b"ZNN2"
NNUE_MAX_BUCKETS = 64
NNUE_QA = 255
NNUE_QB = 64
NNUE_SCALE = 400
NNUE_DIV = NNUE_QA * NNUE_QB  # 16320
NNUE_MAX_EVAL = 20000   # keep wild net outputs far from mate scores
# Position.evaluate() inlines these as literals (hot path); keep in sync.
assert (NNUE_QA, NNUE_SCALE, NNUE_DIV, NNUE_MAX_EVAL) == (255, 400, 16320,
                                                          20000)

# Default network file.  snapshot.py rewrites this line in frozen copies
# (versions/zimua-X.py -> "zimua-X.nnue"); "" means "no default net".
DEFAULT_EVALFILE = "zimua.nnue"

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_evalfile(name):
    """Map an EvalFile option value to an existing path, or None.

    Resolution order for a relative name (first existing file wins):
      1. next to the running script   (<script dir>/<name>; how frozen
         snapshots find versions/zimua-X.nnue)
      2. the script's nnue/ folder     (<script dir>/nnue/<name>; how
         main.py finds nnue/zimua.nnue)
      3. the current working directory
    Absolute paths (and "~" paths) are used as-is."""
    if not name:
        return None
    name = os.path.expanduser(name)
    if os.path.isabs(name):
        return name if os.path.isfile(name) else None
    for cand in (os.path.join(ENGINE_DIR, name),
                 os.path.join(ENGINE_DIR, "nnue", name),
                 os.path.abspath(name)):
        if os.path.isfile(cand):
            return cand
    return None


def nnue_bucket(npieces, buckets):
    """Output bucket for a position with `npieces` pieces (kings
    included) in a net with `buckets` buckets."""
    b = (npieces - 2) // 4
    return 0 if b < 0 else (b if b < buckets else buckets - 1)


def nnue_king_state(ksq, mirror, table):
    """(king bucket, mirrored?) of a perspective whose own king stands on
    `ksq` (0..63, already in that perspective's relative coordinates:
    sq64 for White, sq64 ^ 56 for Black)."""
    m = 1 if mirror and (ksq & 7) >= 4 else 0
    return table[ksq ^ (7 if m else 0)], m


class Network:
    """Quantized ZNN1/ZNN2/ZNN3 network plus per-(piece, 0x88 square) row
    tables.  `outs[b]` = (out_us, out_them, out_bias) of bucket b.

    ZNN3 nets add king buckets: the feature transformer has KB*768 rows and
    each perspective uses the 768-row block of its own king's bucket, with
    the board mirrored left-right (files a<->h) when `mirror` is set and
    that king stands on files e-h.  ZNN1/ZNN2 nets are KB = 1, no mirror."""

    def __init__(self, path, hidden, ft_rows, ft_bias, outs,
                 king_buckets=1, mirror=0, kb_table=None, fmt=None):
        self.path = path
        self.hidden = hidden
        self.buckets = len(outs)
        self.king_buckets = king_buckets
        self.mirror = mirror
        self.kb_table = tuple(kb_table) if kb_table is not None \
            else (0,) * 64
        # File format number (1, 2 or 3); only used for reporting.
        self.format = fmt if fmt is not None else \
            (3 if king_buckets > 1 or mirror else
             2 if self.buckets > 1 else 1)
        self.ft_rows = ft_rows      # KB*768 lists of H ints
        self.ft_bias = ft_bias      # H ints
        self.outs = outs            # B tuples (H ints, H ints, int)
        # Bucket 0 (the only one of a ZNN1 net), kept for convenience.
        self.out_us, self.out_them, self.out_bias = outs[0]
        # A row table maps [piece][0x88 square] to the feature-transformer
        # row of that piece on that square for one perspective in one king
        # state (king bucket, mirrored?).  Shared references to ft_rows,
        # not copies.  rows_w / rows_b: White / Black perspective tables of
        # the king state (0, unmirrored) -- the only ones of a KB=1 net.
        self.rows_w = self.row_table(WHITE, 0, 0)
        self.rows_b = self.row_table(BLACK, 0, 0)
        # King-bucketed nets: ktab[c][king 0x88 square] = row table of
        # perspective c when its own king stands there.  Squares sharing a
        # king state share the same table object, so make() detects a
        # state change with an identity test.  None for KB=1 nets (the
        # fast path never looks at the king).
        if king_buckets > 1 or mirror:
            cache = {(WHITE, 0, 0): self.rows_w, (BLACK, 0, 0): self.rows_b}
            ktab = ([None] * 128, [None] * 128)
            for c in (WHITE, BLACK):
                for sq in VALID_SQUARES:
                    ksq = SQ64[sq] ^ (0 if c == WHITE else 56)
                    kb, m = nnue_king_state(ksq, mirror, self.kb_table)
                    key = (c, kb, m)
                    if key not in cache:
                        cache[key] = self.row_table(c, kb, m)
                    ktab[c][sq] = cache[key]
            self.ktab = ktab
        else:
            self.ktab = None
        # Bundle used by Position.evaluate(): the (out_us, out_them,
        # out_bias) tuple to use, indexed directly by the piece count
        # (0..64, so even odd FENs index safely).
        self.out = tuple(outs[nnue_bucket(n, self.buckets)]
                         for n in range(65))

    def row_table(self, persp, kb, m):
        """[16][128] row table of perspective `persp` (WHITE/BLACK) in king
        state (bucket kb, mirrored m)."""
        ft_rows = self.ft_rows
        flip = (0 if persp == WHITE else 56) ^ (7 if m else 0)
        base = kb * 768
        rows = [[None] * 128 for _ in range(16)]
        for piece in PIECE_CHARS:
            rel = (piece >> 3) ^ persp
            pt = (piece & 7) - 1
            for sq in VALID_SQUARES:
                rows[piece][sq] = \
                    ft_rows[base + (rel * 6 + pt) * 64 + (SQ64[sq] ^ flip)]
        return rows

    def rows_for(self, persp, king_sq):
        """Row table of perspective `persp` with its king on 0x88 square
        `king_sq`."""
        if self.ktab is None:
            return self.rows_w if persp == WHITE else self.rows_b
        return self.ktab[persp][king_sq]


NNUE_MAGIC3 = b"ZNN3"
NNUE_MAX_KING_BUCKETS = 64
ZNN3_HEADER = 4 + 4 + 4 + 4 + 1 + 64    # 81 bytes


def load_network(path):
    """Read a ZNN1, ZNN2 or ZNN3 file with the standard library only.
    Raises ValueError on a malformed file and OSError if it cannot be
    read."""
    with open(path, "rb") as f:
        data = f.read()
    magic = data[:4]
    if len(data) < 8 or magic not in (NNUE_MAGIC, NNUE_MAGIC2, NNUE_MAGIC3):
        raise ValueError("not a ZNN1/ZNN2/ZNN3 network (bad magic)")
    hidden = struct.unpack_from("<i", data, 4)[0]
    if not 1 <= hidden <= 4096:
        raise ValueError("bad hidden size %d" % hidden)
    kbuckets, mirror, table = 1, 0, None
    if magic == NNUE_MAGIC:
        buckets = 1
        start = 8
        fmt = 1
    elif magic == NNUE_MAGIC2:
        if len(data) < 12:
            raise ValueError("truncated ZNN2 header")
        buckets = struct.unpack_from("<i", data, 8)[0]
        if not 1 <= buckets <= NNUE_MAX_BUCKETS:
            raise ValueError("bad bucket count %d" % buckets)
        start = 12
        fmt = 2
    else:
        if len(data) < ZNN3_HEADER:
            raise ValueError("truncated ZNN3 header")
        buckets, kbuckets = struct.unpack_from("<ii", data, 8)
        if not 1 <= buckets <= NNUE_MAX_BUCKETS:
            raise ValueError("bad bucket count %d" % buckets)
        if not 1 <= kbuckets <= NNUE_MAX_KING_BUCKETS:
            raise ValueError("bad king bucket count %d" % kbuckets)
        mirror = data[16]
        if mirror not in (0, 1):
            raise ValueError("bad mirror flag %d" % mirror)
        table = tuple(bytearray(data[17:ZNN3_HEADER]))
        if max(table) >= kbuckets:
            raise ValueError("king bucket table entry %d >= KB=%d"
                             % (max(table), kbuckets))
        start = ZNN3_HEADER
        fmt = 3
    nft = kbuckets * 768 * hidden
    n16 = nft + hidden + buckets * 2 * hidden
    expected = start + 2 * n16 + 4 * buckets
    if len(data) != expected:
        raise ValueError("bad file length %d (expected %d for H=%d, B=%d%s)"
                         % (len(data), expected, hidden, buckets,
                            ", KB=%d" % kbuckets if fmt == 3 else ""))
    arr = array("h")
    if arr.itemsize != 2:
        raise ValueError("platform has no 16-bit array type")
    arr.frombytes(data[start:start + 2 * n16])
    if sys.byteorder != "little":
        arr.byteswap()
    biases = struct.unpack_from("<%di" % buckets, data, start + 2 * n16)
    del data
    # Slice the array row by row rather than converting it to one big
    # list first: with king buckets the FT can hold millions of values,
    # and a full tolist() copy next to the rows doubles the peak memory
    # (notably under PyPy, which does not share small ints).
    ft_rows = [arr[f * hidden:(f + 1) * hidden].tolist()
               for f in range(kbuckets * 768)]
    ft_bias = arr[nft:nft + hidden].tolist()
    outs = []
    for b in range(buckets):
        o = nft + hidden + b * 2 * hidden
        outs.append((arr[o:o + hidden].tolist(),
                     arr[o + hidden:o + 2 * hidden].tolist(), biases[b]))
    del arr
    net = Network(path, hidden, ft_rows, ft_bias, outs, kbuckets, mirror,
                  table, fmt)
    net.file_id = network_file_id(path)
    return net


def network_file_id(path):
    """(abspath, mtime_ns, size) of a net file, or None if it cannot be
    stat'ed.  Used to decide whether an already-loaded net is still current
    (a retrained net may overwrite the same path)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size)


# The active network (None = hand-crafted evaluation).  Positions capture it
# when built (set_fen / refresh_nnue), so change it with set_network() and
# then refresh any live Position.
NETWORK = None


def set_network(net):
    global NETWORK
    NETWORK = net


def load_default_network():
    """Load DEFAULT_EVALFILE if present; silently fall back to HCE."""
    path = resolve_evalfile(DEFAULT_EVALFILE)
    if path is None:
        set_network(None)
        return None
    try:
        net = load_network(path)
    except (OSError, ValueError):
        net = None
    set_network(net)
    return net


# Importing the module activates the default net when it exists, so tools
# that `import main` (tests, datagen) get the same eval as the UCI engine.
load_default_network()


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
        npieces = 0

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
                npieces += 1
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
        # Pieces on the board, kings included (selects the NNUE output
        # bucket).  make()/unmake() adjust it on captures only.  Capped at
        # 64 so a malformed FEN (ranks overflowing 8 files) still indexes
        # Network.out (0..64) safely; a legal board never exceeds 32.
        self.npieces = npieces if npieces < 64 else 64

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
        self.refresh_nnue()

    def refresh_nnue(self, net=None):
        """(Re)build the NNUE accumulators from scratch for the current
        board using `net` (default: the module's active NETWORK).  With no
        network the accumulators are None and evaluate() uses the HCE.
        If the position has move history, the history is unmade and
        replayed so the accumulators stored in the undo entries match the
        new network too (otherwise unmaking past the switch would restore
        accumulators of the wrong net / size)."""
        if net is None:
            net = NETWORK
        if self.undo:
            moves = [u[0] for u in self.undo]
            while self.undo:
                if self.undo[-1][0] == 0:
                    self.unmake_null()
                else:
                    self.unmake()
            self._set_nnue(net)
            for m in moves:
                if m == 0:
                    self.make_null()
                else:
                    self.make(m)
            return
        self._set_nnue(net)

    def _set_nnue(self, net):
        if net is None:
            self.nn_net = self.nn_w = self.nn_b = self.nn_out = None
            self.nn_range = self.nn_ktab = None
            self.acc_w = self.acc_b = None
            return
        self.nn_net = net
        # nn_w / nn_b: each perspective's current row table.  For a
        # king-bucketed (ZNN3) net it depends on that side's king square
        # (nn_ktab, None for KB=1 nets): make() switches it, and rebuilds
        # that accumulator, when a king move changes the king state;
        # unmake() recomputes it from king_sq.
        self.nn_ktab = net.ktab
        self.nn_w = net.rows_for(WHITE, self.king_sq[WHITE])
        self.nn_b = net.rows_for(BLACK, self.king_sq[BLACK])
        self.nn_out = net.out
        self.nn_range = range(net.hidden)
        self.acc_w, self.acc_b = self.nnue_accumulators()

    def nnue_accumulators(self):
        """From-scratch (acc_w, acc_b) for the current board."""
        return self.nnue_scratch(self.nn_w), self.nnue_scratch(self.nn_b)

    def nnue_fill(self):
        """Rebuild any accumulator left pending (None) by a king move that
        changed its perspective's king state; returns (acc_w, acc_b).
        Only king-bucketed (ZNN3) nets ever leave one pending."""
        if self.nn_net is None:
            return None, None
        if self.acc_w is None:
            self.acc_w = self.nnue_scratch(self.nn_w)
        if self.acc_b is None:
            self.acc_b = self.nnue_scratch(self.nn_b)
        return self.acc_w, self.acc_b

    def nnue_scratch(self, rows):
        """From-scratch accumulator of the perspective whose current row
        table is `rows`: ft_bias + the rows of every piece on the board."""
        acc = list(self.nn_net.ft_bias)
        R = self.nn_range
        board = self.board
        for sq in VALID_SQUARES:
            p = board[sq]
            if p:
                r = rows[p][sq]
                for i in R:
                    acc[i] += r[i]
        return acc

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

        acc_w = self.acc_w
        acc_b = self.acc_b
        if acc_w is None or acc_b is None:
            # No net (HCE), or a king-bucketed net with a refresh pending.
            if self.nn_w is not None:
                acc_w, acc_b = self.nnue_fill()
        self.undo.append((move, captured, self.castling, self.ep,
                          self.halfmove, h, self.mg, self.eg, self.phase,
                          self.wpawns, self.bpawns, acc_w, acc_b))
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
            self.npieces -= 1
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
            self.npieces -= 1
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

        # NNUE accumulators: copy each perspective's list and update the
        # copy in place (the old lists live on in the undo entry).  The
        # slice copy + index loop is ~40% faster under PyPy than building
        # the list with a comprehension, and far faster than zip().
        if acc_w is not None:
            R = self.nn_range
            rw = self.nn_w
            rb = self.nn_b
            if flag == FLAG_CASTLE:
                kw = rw[piece]
                kb = rb[piece]
                qw = rw[rook]
                qb = rb[rook]
                x = kw[frm]
                y = kw[to]
                u = qw[r_frm]
                v = qw[r_to]
                n = acc_w[:]
                for i in R:
                    n[i] = n[i] - x[i] + y[i] - u[i] + v[i]
                self.acc_w = n
                x = kb[frm]
                y = kb[to]
                u = qb[r_frm]
                v = qb[r_to]
                n = acc_b[:]
                for i in R:
                    n[i] = n[i] - x[i] + y[i] - u[i] + v[i]
                self.acc_b = n
            elif captured or flag == FLAG_EP:
                if captured:
                    csq = to
                    cap = captured
                else:
                    csq = cap_sq
                    cap = cap_piece
                x = rw[piece][frm]
                y = rw[new_piece][to]
                z = rw[cap][csq]
                n = acc_w[:]
                for i in R:
                    n[i] = n[i] - x[i] + y[i] - z[i]
                self.acc_w = n
                x = rb[piece][frm]
                y = rb[new_piece][to]
                z = rb[cap][csq]
                n = acc_b[:]
                for i in R:
                    n[i] = n[i] - x[i] + y[i] - z[i]
                self.acc_b = n
            else:
                x = rw[piece][frm]
                y = rw[new_piece][to]
                n = acc_w[:]
                for i in R:
                    n[i] = n[i] - x[i] + y[i]
                self.acc_w = n
                x = rb[piece][frm]
                y = rb[new_piece][to]
                n = acc_b[:]
                for i in R:
                    n[i] = n[i] - x[i] + y[i]
                self.acc_b = n

        if piece & 7 == KING:
            self.king_sq[color] = to
            # King-bucketed net: if the mover's king state (bucket or
            # mirror side) changed, its perspective needs the new row
            # table and a from-scratch accumulator (the incremental update
            # above used the old table and is discarded).  The rebuild is
            # lazy: the accumulator is set to None and rebuilt by
            # nnue_fill() on the first evaluate() / make() / make_null()
            # from this position, so a king move the search rejects as
            # illegal (or prunes before using) costs nothing.  The
            # opponent's perspective was updated incrementally: its king
            # did not move.
            kt = self.nn_ktab
            if kt is not None:
                t = kt[color][to]
                if color == WHITE:
                    if t is not self.nn_w:
                        self.nn_w = t
                        self.acc_w = None
                elif t is not self.nn_b:
                    self.nn_b = t
                    self.acc_b = None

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
         h, mg, eg, phase, wpawns, bpawns,
         self.acc_w, self.acc_b) = self.undo.pop()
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
            self.npieces += 1

        if flag == FLAG_EP:
            cap_sq = to - 16 if color == WHITE else to + 16
            cap_piece = PAWN | ((color ^ 1) << 3)
            board[cap_sq] = cap_piece
            self.counts[cap_piece] += 1
            self.npieces += 1
        elif flag == FLAG_CASTLE:
            if to == frm + 2:
                r_frm, r_to = frm + 3, frm + 1
            else:
                r_frm, r_to = frm - 4, frm - 1
            board[r_frm] = board[r_to]
            board[r_to] = EMPTY

        if piece & 7 == KING:
            self.king_sq[color] = frm
            kt = self.nn_ktab
            if kt is not None:
                # Restore the king state's row table (the accumulator
                # itself came back from the undo entry).
                if color == WHITE:
                    self.nn_w = kt[WHITE][frm]
                else:
                    self.nn_b = kt[BLACK][frm]

    def make_null(self):
        if self.acc_w is None or self.acc_b is None:
            if self.nn_w is not None:
                self.nnue_fill()
        self.undo.append((0, 0, self.castling, self.ep,
                          self.halfmove, self.hash, self.mg, self.eg,
                          self.phase, self.wpawns, self.bpawns,
                          self.acc_w, self.acc_b))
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
         self.wpawns, self.bpawns, self.acc_w, self.acc_b) = self.undo.pop()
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
        """Static evaluation (centipawns) from the side to move's
        perspective: the NNUE network when one is active for this position,
        otherwise the hand-crafted evaluation (evaluate_hce)."""
        out = self.nn_out
        if out is None:
            # Hand-crafted eval, inlined (hot path; identical to
            # evaluate_hce(), which tests.py checks).
            pmg, peg = self.pawn_structure()
            mg = self.mg + pmg
            eg = self.eg + peg
            phase = self.phase if self.phase < TOTAL_PHASE else TOTAL_PHASE
            blended = mg * phase + eg * (TOTAL_PHASE - phase)
            score = blended // TOTAL_PHASE if blended >= 0 \
                else -(-blended // TOTAL_PHASE)
            return (score if self.side == WHITE else -score) + 10  # tempo
        # Literals: QA=255, SCALE=400, QA*QB=16320, clamp 20000.
        if self.side == WHITE:
            us = self.acc_w
            them = self.acc_b
        else:
            us = self.acc_b
            them = self.acc_w
        if us is None or them is None:
            self.nnue_fill()          # pending king-bucket refresh
            return self.evaluate()
        w_us, w_them, s = out[self.npieces]   # output bucket by material
        for i in self.nn_range:
            a = us[i]
            if a > 0:
                s += (a if a < 255 else 255) * w_us[i]
            a = them[i]
            if a > 0:
                s += (a if a < 255 else 255) * w_them[i]
        # Truncate toward zero so mirrored positions evaluate symmetrically.
        if s >= 0:
            v = s * 400 // 16320
            return v if v < 20000 else 20000
        v = -((-s * 400) // 16320)
        return v if v > -20000 else -20000

    def evaluate_nn(self):
        """NNUE eval (side to move) or None when no network is active."""
        return None if self.nn_out is None else self.evaluate()

    def evaluate_hce(self):
        """Hand-crafted evaluation (PeSTO + passed pawns + tempo) from the
        side to move's perspective.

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


class TimeUp(Exception):
    pass


# ---------------------------------------------------------------------------
# Syzygy endgame tablebases (optional)
#
# Probing uses python-chess's chess.syzygy module (GPL-3.0), imported at run
# time only when the SyzygyPath option is set; nothing of it is bundled, so
# the engine stays dependency-free.  Without SyzygyPath the search runs
# exactly as before (one `self.tb is not None` test per negamax node).
#
# Scores: a tablebase win is TB_WIN - ply (a loss the negation), above any
# static eval (|eval| <= 20000) and far below MATE_BOUND, so mate scores
# and mate-distance logic are untouched.  25000 (not 30000) keeps reported
# TB wins clear of the "mate" display range of tooling that maps mates to
# +/-30000 cp (tournament.py shows |cp| >= 29000 as M<n>), while still
# far above the 700 cp win-adjudication threshold of match.py /
# tournament.py.  Cursed wins / blessed losses (drawn by the 50-move rule)
# score 0 like any draw.
# ---------------------------------------------------------------------------

TB_WIN = 25000
# Scores beyond +/-TB_BOUND (TB wins/losses and mates) are ply-relative:
# the TT stores them relative to the node (score + ply for wins) and the
# read undoes it, so distances stay right across transpositions and moves.
# Without tables no search score lies in (TB_BOUND, MATE_BOUND], so this
# matches the old mate-only adjustment exactly.
TB_BOUND = TB_WIN - MAX_PLY
TB_CACHE_LIMIT = 1 << 18   # in-search WDL probe cache entries

_SYZYGY_MODULE = None      # chess.syzygy once imported
_SYZYGY_SOURCE = ""        # where it came from, for the status line


def import_chess_syzygy():
    """Import python-chess's chess.syzygy.  Returns (module, None) or
    (None, message).  When it is not importable as is, a project
    virtualenv next to the running script (or in its parent directory,
    for versions/zimua-X.py) is tried: <dir>/.venv/lib/python*/
    site-packages (CPython venv), <dir>/.venv/lib/pypy*/site-packages
    (PyPy venv) or <dir>/.venv/Lib/site-packages (Windows).  python-chess
    is pure Python, so a CPython venv's copy also works under PyPy."""
    global _SYZYGY_MODULE, _SYZYGY_SOURCE
    if _SYZYGY_MODULE is not None:
        return _SYZYGY_MODULE, None
    try:
        import chess.syzygy
        _SYZYGY_MODULE = chess.syzygy
        return _SYZYGY_MODULE, None
    except ImportError:
        pass
    import glob
    tried = []
    for d in (ENGINE_DIR, os.path.dirname(ENGINE_DIR)):
        cands = []
        for pat in (("lib", "python*"), ("lib", "pypy*"), ("Lib",)):
            cands += sorted(glob.glob(os.path.join(
                d, ".venv", *(pat + ("site-packages",)))))
        for sp in cands:
            if sp in sys.path:
                continue
            tried.append(sp)
            sys.path.append(sp)
            try:
                import chess.syzygy
                _SYZYGY_MODULE = chess.syzygy
                _SYZYGY_SOURCE = sp
                return _SYZYGY_MODULE, None
            except ImportError:
                for name in [n for n in sys.modules
                             if n == "chess" or n.startswith("chess.")]:
                    del sys.modules[name]
            finally:
                sys.path.remove(sp)
    return None, ("python-chess not found, needed for Syzygy probing%s; "
                  "install it for this interpreter, e.g. "
                  "'pypy3 -m pip install --user chess' (or use a PyPy venv)"
                  % ("; also tried " + ", ".join(tried) if tried else ""))


class Syzygy:
    """A set of Syzygy tables opened through chess.syzygy.

    `paths` may name several directories separated by os.pathsep.
    Raises ValueError / OSError when nothing usable is found."""

    def __init__(self, paths, module):
        self.module = module
        self.chess = sys.modules["chess"]
        dirs = [d for d in paths.split(os.pathsep) if d.strip()]
        if not dirs:
            raise ValueError("empty path")
        tb = module.Tablebase()
        try:
            for d in dirs:
                d = os.path.expanduser(d.strip())
                if not os.path.isdir(d):
                    raise ValueError("'%s' is not a directory" % d)
                tb.add_directory(d)
            wdl = {id(t): k for k, t in tb.wdl.items()}
            dtz = {id(t): k for k, t in tb.dtz.items()}
            if not wdl:
                raise ValueError("no Syzygy tables (*.rtbw) in '%s'" % paths)
        except Exception:
            tb.close()
            raise
        self.tb = tb
        self.bad_tables = set()
        self.wdl_count = len(wdl)
        self.dtz_count = len(dtz)
        # "KQvKR" -> 5 pieces (the key minus the 'v').
        self.max_pieces = max(len(k) - 1 for k in tb.wdl)
        # Building a chess.Board through its bitboard attributes is ~7x
        # faster than via a FEN; verify it once and fall back if this
        # python-chess version disagrees.
        self.fast_board = True
        try:
            for fen in ("8/8/2k5/8/2Pp4/8/3R4/2K5 b - c3 0 1",
                        "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"):
                if self.board(Position(fen)).fen() != \
                        self.chess.Board(fen).fen():
                    self.fast_board = False
        except Exception:
            self.fast_board = False

    def describe(self):
        return ("Syzygy: %d WDL and %d DTZ tables, up to %d pieces "
                "(python-chess %s%s)"
                % (self.wdl_count, self.dtz_count, self.max_pieces,
                   getattr(self.chess, "__version__", "?"),
                   " from " + _SYZYGY_SOURCE if _SYZYGY_SOURCE else ""))

    def close(self):
        self.tb.close()

    def board(self, pos):
        """chess.Board for `pos` (callers ensure no castling rights)."""
        chess = self.chess
        if not self.fast_board:
            return chess.Board(pos.to_fen())
        bb = [0] * 16
        board = pos.board
        for sq in VALID_SQUARES:
            p = board[sq]
            if p:
                bb[p] |= 1 << SQ64[sq]
        b = chess.Board(None)
        b.pawns = bb[WP] | bb[BP]
        b.knights = bb[WN] | bb[BN]
        b.bishops = bb[WB] | bb[BB]
        b.rooks = bb[WR] | bb[BR]
        b.queens = bb[WQ] | bb[BQ]
        b.kings = bb[WK] | bb[BK]
        w = bb[WP] | bb[WN] | bb[WB] | bb[WR] | bb[WQ] | bb[WK]
        k = bb[BP] | bb[BN] | bb[BB] | bb[BR] | bb[BQ] | bb[BK]
        b.occupied_co[chess.WHITE] = w
        b.occupied_co[chess.BLACK] = k
        b.occupied = w | k
        b.promoted = 0
        b.turn = pos.side == WHITE
        b.castling_rights = 0
        b.ep_square = SQ64[pos.ep] if pos.ep >= 0 else None
        b.halfmove_clock = pos.halfmove
        b.fullmove_number = pos.fullmove
        return b

    def probe_wdl(self, pos):
        """WDL (-2..2, side to move, assuming a fresh 50-move counter) or
        None when the position is not covered (or a table is unreadable)."""
        try:
            return self.tb.probe_wdl(self.board(pos))
        except KeyError:
            return None
        except Exception as exc:
            self._bad_table(exc)
            return None

    def probe_dtz(self, pos):
        try:
            return self.tb.probe_dtz(self.board(pos))
        except KeyError:
            return None
        except Exception as exc:
            self._bad_table(exc)
            return None

    def _bad_table(self, exc):
        """A corrupt / truncated table file (python-chess raises e.g.
        ValueError 'invalid file size' or an mmap error): treat the
        position as not covered and report each distinct error once."""
        msg = str(exc)
        if msg not in self.bad_tables:
            self.bad_tables.add(msg)
            print("info string Syzygy: probe failed, ignoring table: %s"
                  % msg, flush=True)


# Mover's DTZ for a zeroing move, by the WDL of the resulting position
# (from the mover's view): win -> 1, cursed win -> 101, ...
_DTZ_BEFORE_ZEROING = {2: 1, 1: 101, 0: 0, -1: -101, -2: -1}


class Searcher:
    # Rough bytes per TT entry (int key + tuple value + dict overhead),
    # used to size the table from the UCI Hash option.
    TT_ENTRY_BYTES = 150

    def __init__(self):
        self.tt = {}
        self.tt_limit = 512 * 1024 * 1024 // self.TT_ENTRY_BYTES
        self.root_partial = None  # (move, score) completed in this iteration
        self.stop = False
        self.nodes = 0
        self.seldepth = 0
        self.deadline = None
        self.node_limit = None
        self.killers = [[0, 0] for _ in range(MAX_PLY + 2)]
        self.history = [[0] * 16384, [0] * 16384]
        # Syzygy (see set_tablebase): None = off.
        self.tb = None
        self.tb_limit = 0        # probe positions with <= this many pieces
        self.tb_depth = 1        # min remaining depth for in-search probes
        self.tb_hits = 0
        self.tb_cache = {}

    def new_game(self):
        self.tt.clear()
        self.history = [[0] * 16384, [0] * 16384]
        self.tb_cache.clear()

    def set_tablebase(self, tb, probe_limit=7, probe_depth=1):
        """Use Syzygy tables `tb` (a Syzygy, or None to switch probing
        off).  Positions with at most min(probe_limit, tb.max_pieces)
        pieces are probed.  Only call between searches."""
        if tb is not self.tb:
            # TT scores were produced with / without the old tables.
            self.tt.clear()
            self.tb_cache.clear()
        self.tb = tb
        self.tb_limit = min(probe_limit, tb.max_pieces) if tb else 0
        self.tb_depth = probe_depth

    def tb_probe_wdl(self, pos):
        """Cached in-search WDL probe (positions with a fresh 50-move
        counter only, so the hash identifies the result)."""
        cache = self.tb_cache
        h = pos.hash
        if h in cache:
            wdl = cache[h]
        else:
            wdl = self.tb.probe_wdl(pos)
            if len(cache) >= TB_CACHE_LIMIT:
                cache.clear()
            cache[h] = wdl
        if wdl is not None:
            self.tb_hits += 1
        return wdl

    def tb_root_probe(self, pos, legal):
        """Rank the root moves with the tablebases.  Returns None when no
        move can be probed, else (best_class, info, use_dtz) where
        best_class is the best PROVEN class (None if none is proven) and
        info is a list of (cls, dtz, mate, move): cls is the
        50-move-aware result for the mover (2 win, 1 cursed win, 0 draw,
        -1 blessed loss, -2 loss), dtz the mover's distance to a zeroing
        move in plies (positive when winning), mate whether the move
        mates; cls is None when that move cannot be probed (a table it
        leads to is missing), so a partial table set still rules out the
        moves proven worse instead of giving up on the whole root.  When a
        DTZ probe fails (no .rtbz file, or a table its 1-ply search needs
        is missing) the moves are ranked by WDL alone (use_dtz False,
        dtz 0, no 50-move awareness), like Stockfish's root_probe_wdl."""
        tb = self.tb
        cnt50 = pos.halfmove
        info = []
        for m in legal:
            pos.make(m)
            d = None
            zcls = None
            try:
                mate = False
                if not pos.has_legal_move():
                    mate = pos.in_check()
                    d = 1 if mate else 0
                elif pos.is_threefold():
                    d = 0
                elif pos.halfmove == 0:
                    wdl = tb.probe_wdl(pos)
                    if wdl is None:
                        d = "unknown"
                        continue
                    d = _DTZ_BEFORE_ZEROING[-wdl]
                    # A zeroing move resets the clock (even at 99), so
                    # its class is the child's WDL as is.
                    zcls = -wdl
                else:
                    dtz = tb.probe_dtz(pos)
                    if dtz is not None:
                        d = -dtz
                        d = d + 1 if d > 0 else d - 1 if d < 0 else 0
            finally:
                pos.unmake()
                if d == "unknown":
                    info.append((None, 0, False, m))
            if d == "unknown":
                continue
            if d is None:
                return self.tb_root_probe_wdl(pos, legal)
            self.tb_hits += 1
            if mate:
                cls = 2
            elif zcls is not None:
                cls = zcls
            elif d > 0:
                cls = 2 if d + cnt50 <= 99 else 1
            elif d < 0:
                cls = -2 if -d + cnt50 <= 100 else -1
            else:
                cls = 0
            info.append((cls, d, mate, m))
        return self._tb_rank(info, True)

    @staticmethod
    def _tb_rank(info, use_dtz):
        known = [i[0] for i in info if i[0] is not None]
        if not known:
            return None
        return max(known), info, use_dtz

    def tb_root_probe_wdl(self, pos, legal):
        """WDL-only fallback of tb_root_probe (see there)."""
        tb = self.tb
        info = []
        for m in legal:
            pos.make(m)
            try:
                mate = False
                if not pos.has_legal_move():
                    mate = pos.in_check()
                    cls = 2 if mate else 0
                elif pos.is_threefold():
                    cls = 0
                else:
                    wdl = tb.probe_wdl(pos)
                    cls = None if wdl is None else -wdl
            finally:
                pos.unmake()
            if cls is not None:
                self.tb_hits += 1
            info.append((cls, 0, mate, m))
        return self._tb_rank(info, False)

    def tb_node(self, pos, depth, ply, h, tt_move):
        """In-search Syzygy WDL probe (negamax, ply > 0).  Only right
        after a capture / pawn move (a fresh 50-move counter, which the
        WDL tables assume).  Returns the score (also stored in the TT) or
        None when the node is not probed.  Kept out of negamax so the hot
        path with tables off is a single `self.tb is not None` test."""
        if (pos.halfmove or pos.npieces > self.tb_limit or pos.castling
                or depth < self.tb_depth):
            return None
        wdl = self.tb_probe_wdl(pos)
        if wdl is None:
            return None
        if wdl > 1:
            score, flag = TB_WIN - ply, TT_LOWER
        elif wdl < -1:
            if pos.in_check() and not pos.has_legal_move():
                # Checkmated: report the mate, not a TB loss.
                return -MATE + ply
            score, flag = ply - TB_WIN, TT_UPPER
        else:
            score, flag = 0, TT_EXACT
        if len(self.tt) >= self.tt_limit:
            self.tt.clear()
        # Stored node-relative (see TB_BOUND): +/-TB_WIN.
        self.tt[h] = (min(depth + 6, MAX_PLY), flag,
                      TB_WIN if wdl > 1 else -TB_WIN if wdl < -1 else 0,
                      tt_move)
        return score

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
                if score > TB_BOUND:
                    score -= ply
                elif score < -TB_BOUND:
                    score += ply
                if e_flag == TT_EXACT:
                    return score
                if e_flag == TT_LOWER and score >= beta:
                    return score
                if e_flag == TT_UPPER and score <= alpha:
                    return score

        # Syzygy WDL probe (see tb_node).
        if self.tb is not None and ply > 0:
            score = self.tb_node(pos, depth, ply, h, tt_move)
            if score is not None:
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
                if (depth >= 3 and legal > 4 and is_quiet and not in_check):
                    reduction = 1 if legal < 12 else 2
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
        if store > TB_BOUND:
            store += ply
        elif store < -TB_BOUND:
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
                # A completed search that beat alpha: usable even if the
                # rest of this iteration is aborted (see search()).
                self.root_partial = (m, score)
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
               info=True, soft_limit=-1.0):
        """Iterative deepening search.  Returns (best_move, score).

        time_limit is the hard limit (seconds): the search is aborted when
        it runs out.  soft_limit is when to stop STARTING new iterations:
        None = keep iterating until the hard limit (fixed time per move,
        where unused time is lost anyway); a number = that many seconds;
        the default (-1) keeps the old rule of half the hard limit.  An
        aborted iteration is not wasted: if any root move's search in it
        completed with a score above the window's alpha (the previous best
        move is searched first), the best such move is played."""
        if soft_limit is not None and soft_limit < 0:
            soft_limit = time_limit * 0.5 if time_limit is not None else None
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

        # Root in tablebase range: play a won position straight from the
        # DTZ tables; otherwise (or with WDL-only ranking) search only the
        # moves that keep the best result, and report the tablebase score.
        self.tb_hits = 0
        tb_score = None
        if (self.tb is not None and pos.npieces <= self.tb_limit
                and not pos.castling):
            ranked = self.tb_root_probe(pos, legal)
            if ranked is not None:
                best_cls, tb_info, use_dtz = ranked
                if best_cls == 2 and (use_dtz or any(i[2] for i in tb_info)):
                    # Mate in one first, then the fastest zeroing move.
                    _, d, mate, move = min(
                        (i for i in tb_info if i[0] == 2),
                        key=lambda i: (not i[2], i[1]))
                    score = MATE - 1 if mate else TB_WIN - d
                    if info:
                        elapsed = time.time() - start
                        print("info depth 1 seldepth 1 %s nodes 0 nps 0 "
                              "tbhits %d time %d pv %s" % (
                                  "score mate 1" if mate
                                  else "score cp %d" % score,
                                  self.tb_hits, int(elapsed * 1000),
                                  move_to_uci(move)), flush=True)
                    return move, score
                keep = [i for i in tb_info if i[0] == best_cls]
                unknown = [i for i in tb_info if i[0] is None]
                if unknown:
                    # Partial tables: keep the moves proven to hold the
                    # best known result plus the moves that could not be
                    # probed (one of those might be better), drop only the
                    # moves proven worse, and report the search's score.
                    if best_cls == -2 and use_dtz:
                        longest = min(i[1] for i in keep)
                        keep = [i for i in keep if i[1] == longest]
                    legal = [i[3] for i in keep + unknown]
                elif best_cls == 2:
                    # WDL tables only: search the winning moves.
                    tb_score = TB_WIN - 1
                elif best_cls == -2 and not use_dtz:
                    tb_score = 1 - TB_WIN
                elif best_cls == -2:
                    # Lost: resist as long as possible (longest DTZ).
                    longest = min(i[1] for i in keep)
                    keep = [i for i in keep if i[1] == longest]
                    tb_score = -TB_WIN - longest
                else:
                    tb_score = 0
                if not unknown:
                    legal = [i[3] for i in keep]

        best_move = legal[0]
        best_score = -INF
        out_score = best_score
        board = pos.board
        # An aborted iteration (TimeUp) unwinds the stack via the exception,
        # skipping the unmake() calls; remember the depth so the position
        # can be restored to the root afterwards.
        root_undo = len(pos.undo)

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

            self.root_partial = None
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
                # Take back the moves (and null moves) the aborted search
                # left on the board so the caller gets its position back.
                undo = pos.undo
                while len(undo) > root_undo:
                    if undo[-1][0] == 0:
                        pos.unmake_null()
                    else:
                        pos.unmake()
                # Keep what the aborted iteration did complete: the best
                # root move whose search finished above alpha (the previous
                # best is searched first, so this is deeper information).
                partial = self.root_partial
                if partial is not None:
                    best_move, best_score = partial
                    if info:
                        elapsed = time.time() - start
                        out = best_score
                        if tb_score is not None and abs(out) <= MATE_BOUND:
                            out = tb_score
                        if abs(out) > MATE_BOUND:
                            mate_in = (MATE - abs(out) + 1) // 2
                            score_str = "score mate %d" % (
                                mate_in if out > 0 else -mate_in)
                        else:
                            score_str = "score cp %d" % out
                        print("info depth %d seldepth %d %s nodes %d nps %d "
                              "time %d pv %s" % (
                                  depth, max(self.seldepth, depth),
                                  score_str, self.nodes,
                                  int(self.nodes / max(elapsed, 0.001)),
                                  int(elapsed * 1000),
                                  move_to_uci(best_move)), flush=True)
                break

            best_move = iter_best
            best_score = iter_score
            # Root in the tablebases: its (50-move-aware) result is the
            # score, unless the search proved a mate.
            out_score = best_score
            if tb_score is not None and abs(best_score) <= MATE_BOUND:
                out_score = tb_score
            elapsed = time.time() - start

            if info:
                if abs(out_score) > MATE_BOUND:
                    mate_in = (MATE - abs(out_score) + 1) // 2
                    score_str = "score mate %d" % (mate_in if out_score > 0
                                                   else -mate_in)
                else:
                    score_str = "score cp %d" % out_score
                pv = self.pv_line(pos, best_move, depth)
                print("info depth %d seldepth %d %s nodes %d nps %d%s "
                      "hashfull %d time %d pv %s" % (
                          depth, max(self.seldepth, depth), score_str,
                          self.nodes,
                          int(self.nodes / max(elapsed, 0.001)),
                          "" if self.tb is None
                          else " tbhits %d" % self.tb_hits,
                          min(1000, len(self.tt) * 1000 // self.tt_limit),
                          int(elapsed * 1000),
                          " ".join(move_to_uci(m) for m in pv)), flush=True)

            # A forced mate found: no point searching deeper.
            if abs(best_score) > MATE_BOUND:
                break
            # Stop starting iterations past the soft limit (None: use the
            # whole hard limit; aborted iterations keep their completed
            # root moves, so starting one late is not wasted).
            if soft_limit is not None and elapsed > soft_limit:
                break
            if len(legal) == 1 and time_limit is not None:
                break

        return best_move, out_score


# ---------------------------------------------------------------------------
# UCI protocol
# ---------------------------------------------------------------------------

VERSION = "1.11-dev"
ENGINE_NAME = "Zimua " + VERSION
ENGINE_AUTHOR = "Dominic Plouffe"


class UCIEngine:
    def __init__(self):
        self.pos = Position()
        self.searcher = Searcher()
        self.search_thread = None
        self.think_time = 0        # ThinkTime option (seconds); 0 = disabled
        self.move_overhead = 0.05  # seconds reserved for I/O latency
        self.eval_file = DEFAULT_EVALFILE  # EvalFile option
        self.use_nnue = True               # UseNNUE option
        self.eval_note_pending = False     # report eval choice at isready
        self.eval_note = self.apply_eval_options()
        self.syzygy_path = ""      # SyzygyPath option ("" = no tablebases)
        self.syzygy_limit = 7      # SyzygyProbeLimit option
        self.syzygy_depth = 1      # SyzygyProbeDepth option
        self.tablebase = None      # open Syzygy tables, or None
        self.tb_note = None        # report tablebase status at isready

    # -- Syzygy tablebases -----------------------------------------------------

    def apply_syzygy_options(self, reopen):
        """(Re)open the tables named by SyzygyPath when `reopen`, then
        hand them and the probe limits to the searcher.  Never raises: a
        problem is reported as an info string and probing stays off."""
        self.wait_for_search()
        if reopen:
            if self.tablebase is not None:
                self.searcher.set_tablebase(None)
                self.tablebase.close()
                self.tablebase = None
            path = self.syzygy_path
            if not path:
                self.tb_note = "Syzygy: off (SyzygyPath is empty)"
            else:
                module, err = import_chess_syzygy()
                if module is None:
                    self.tb_note = "Syzygy: off (%s)" % err
                else:
                    try:
                        self.tablebase = Syzygy(path, module)
                        self.tb_note = self.tablebase.describe()
                    except Exception as exc:
                        self.tb_note = ("Syzygy: off (SyzygyPath '%s' "
                                        "unusable: %s)" % (path, exc))
        self.searcher.set_tablebase(self.tablebase, self.syzygy_limit,
                                    self.syzygy_depth)
        if self.tablebase is not None:
            self.tb_note = "%s; probing <= %d pieces, depth >= %d" % (
                self.tablebase.describe(), self.searcher.tb_limit,
                self.syzygy_depth)

    # -- evaluation selection ------------------------------------------------

    def apply_eval_options(self):
        """Activate the network chosen by EvalFile/UseNNUE (or the HCE),
        rebuild the current position's accumulators, and return a one-line
        description of the evaluation in use."""
        self.wait_for_search()
        net, note = None, None
        if not self.use_nnue:
            note = "HCE (UseNNUE is false)"
        else:
            path = resolve_evalfile(self.eval_file)
            if not self.eval_file:
                note = "HCE (EvalFile is empty)"
            elif path is None:
                note = "HCE (EvalFile '%s' not found)" % self.eval_file
            elif NETWORK is not None and \
                    getattr(NETWORK, "file_id", None) is not None and \
                    NETWORK.file_id == network_file_id(path):
                net = NETWORK   # same file, unchanged on disk
            else:
                try:
                    net = load_network(path)
                except (OSError, ValueError) as exc:
                    note = "HCE (EvalFile '%s' unusable: %s)" % (path, exc)
        if net is not None:
            note = "NNUE %s (H=%d)" % (net.path, net.hidden)
            if net.buckets > 1:
                note = note[:-1] + ", B=%d)" % net.buckets
            if net.format == 3:
                note = note[:-1] + ", KB=%d%s)" % (
                    net.king_buckets, ", mirror" if net.mirror else "")
        # The interpreter matters a lot for NNUE speed (CPython pays far
        # more per accumulator element than PyPy), so report it.
        note += " on %s" % platform.python_implementation()
        if net is not NETWORK:
            # Scores in the TT (and the history tables) belong to the old
            # evaluator; reusing them would replay its results.
            self.searcher.new_game()
        set_network(net)
        self.pos.refresh_nnue()
        return note

    # -- time management -------------------------------------------------------

    def allocate_time(self, params):
        """Return the hard time limit in seconds for this search, or None
        (see allocate_times for the soft limit)."""
        return self.allocate_times(params)[0]

    def allocate_times(self, params):
        """Return (hard, soft) time limits in seconds for this search.

        Fixed time per move (movetime, ThinkTime): hard = the time, soft =
        None -- unused time is lost, so iterate until the deadline.
        Clock (wtime/btime): a target of remaining/movestogo + 0.75 inc
        (capped at a quarter of the remaining time); no new iteration is
        started after 0.6 x target, and the search is aborted at
        min(3 x target, 0.35 x remaining). Unused time carries over to
        later moves."""
        if params.get("infinite"):
            return None, None
        if self.think_time > 0:
            return self.think_time, None
        if "movetime" in params:
            return max(0.05, params["movetime"] / 1000.0
                       - self.move_overhead), None

        my_time = params.get("wtime" if self.pos.side == WHITE else "btime")
        my_inc = params.get("winc" if self.pos.side == WHITE else "binc", 0)
        if my_time is not None:
            remaining = my_time / 1000.0
            inc = my_inc / 1000.0
            movestogo = params.get("movestogo", 30)
            target = remaining / max(movestogo, 1) + inc * 0.75
            target = min(target, remaining * 0.25)
            hard = min(target * 3.0, remaining * 0.35)
            hard = max(0.05, hard - self.move_overhead)
            soft = max(0.02, min(target * 0.6, hard))
            return hard, soft

        if "depth" in params or "nodes" in params:
            return None, None
        return 5.0, None  # bare "go"

    def allocate_time_legacy(self, params):
        """The pre-1.11 single limit (kept for reference/tests)."""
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

    def print_eval_note(self):
        print("info string eval: %s" % self.eval_note, flush=True)
        self.eval_note_pending = False

    def cmd_uci(self):
        print("id name %s" % ENGINE_NAME, flush=True)
        print("id author %s" % ENGINE_AUTHOR, flush=True)
        print("option name Hash type spin default 512 min 1 max 4096",
              flush=True)
        print("option name ThinkTime type spin default 0 min 0 max 3600",
              flush=True)
        print("option name MoveOverhead type spin default 50 min 0 max 5000",
              flush=True)
        print("option name EvalFile type string default %s"
              % (DEFAULT_EVALFILE or "<empty>"), flush=True)
        print("option name UseNNUE type check default true", flush=True)
        print("option name SyzygyPath type string default <empty>",
              flush=True)
        print("option name SyzygyProbeLimit type spin default 7 min 0 max 7",
              flush=True)
        print("option name SyzygyProbeDepth type spin default 1 min 1 "
              "max 100", flush=True)
        self.print_eval_note()
        print("uciok", flush=True)

    SETOPTION_RE = re.compile(
        r"\s*setoption\s+name\s+(.*?)(?:\s+value(?:\s(.*))?)?\s*$",
        re.DOTALL)

    def cmd_setoption(self, line):
        # setoption name <id> [value <x>]
        # Parsed from the raw line (not whitespace-split tokens) so string
        # values such as EvalFile paths keep runs of spaces / tabs intact.
        m = self.SETOPTION_RE.match(line)
        if not m:
            return
        try:
            name = " ".join(m.group(1).split()).lower()
            raw_value = m.group(2) or ""
            value = raw_value.strip()
            if name == "thinktime":
                self.think_time = max(0, int(value))
            elif name == "moveoverhead":
                self.move_overhead = max(0, int(value)) / 1000.0
            elif name == "hash":
                mb = min(4096, max(1, int(value)))
                self.searcher.tt_limit = \
                    mb * 1024 * 1024 // Searcher.TT_ENTRY_BYTES
                self.searcher.tt.clear()
            elif name == "evalfile":
                if value == "<empty>" or not value:
                    self.eval_file = ""
                elif resolve_evalfile(raw_value) is not None:
                    self.eval_file = raw_value   # exact path, spaces kept
                else:
                    self.eval_file = value
                self.eval_note = self.apply_eval_options()
                self.eval_note_pending = True
            elif name == "usennue":
                self.use_nnue = value.strip().lower() not in (
                    "false", "0", "off", "no")
                self.eval_note = self.apply_eval_options()
                self.eval_note_pending = True
            elif name == "syzygypath":
                self.syzygy_path = "" if value == "<empty>" else value
                self.apply_syzygy_options(reopen=True)
            elif name == "syzygyprobelimit":
                self.syzygy_limit = min(7, max(0, int(value)))
                self.apply_syzygy_options(reopen=False)
            elif name == "syzygyprobedepth":
                self.syzygy_depth = min(100, max(1, int(value)))
                self.apply_syzygy_options(reopen=False)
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
        time_limit, soft_limit = self.allocate_times(params)
        max_depth = params.get("depth", MAX_PLY)
        node_limit = params.get("nodes")

        # An exception mid-tree leaves self.pos with the tree's moves
        # still made: remember the root to unwind to.  (No move generation
        # here: doing it before the search slows PyPy's search ~40%.)
        root_undo = len(self.pos.undo)

        def run():
            try:
                move, _ = self.searcher.search(
                    self.pos, max_depth=max_depth,
                    time_limit=time_limit, node_limit=node_limit,
                    soft_limit=soft_limit)
            except Exception as exc:  # never die silently mid-game
                print("info string search error: %s" % exc, flush=True)
                undo = self.pos.undo
                while len(undo) > root_undo:
                    if undo[-1][0] == 0:
                        self.pos.unmake_null()
                    else:
                        self.pos.unmake()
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
            raw_line = line.rstrip("\r\n")
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            cmd, args = tokens[0], tokens[1:]

            try:
                if cmd == "uci":
                    self.cmd_uci()
                elif cmd == "isready":
                    if self.eval_note_pending:
                        self.print_eval_note()
                    if self.tb_note is not None:
                        print("info string %s" % self.tb_note, flush=True)
                        self.tb_note = None
                    print("readyok", flush=True)
                elif cmd == "setoption":
                    self.cmd_setoption(raw_line)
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
                    nn = self.pos.evaluate_nn()
                    if nn is not None:
                        print("info string NNUE eval (side to move): %d cp"
                              % nn, flush=True)
                    print("info string HCE eval (side to move): %d cp"
                          % self.pos.evaluate_hce(), flush=True)
                    print("info string static eval (side to move): %d cp"
                          % self.pos.evaluate(), flush=True)
            except Exception as exc:
                print("info string error: %s" % exc, flush=True)


def main():
    UCIEngine().loop()


if __name__ == "__main__":
    main()
