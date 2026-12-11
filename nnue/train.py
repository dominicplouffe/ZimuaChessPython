#!/usr/bin/env python3
"""Zimua NNUE trainer.

Trains a (KB*768 -> H)x2 -> 1 network (KB king buckets with left-right
mirroring, B material-selected output buckets) on self-play data produced by
nnue/datagen.py and exports it in the quantized "ZNN1" (B = 1, KB = 1),
"ZNN2" (B > 1, KB = 1) or "ZNN3" (king buckets) format read by the engine
(main.py).  See nnue/README.md for the full contract.

Requires PyTorch + numpy (training tooling only; the engine stays stdlib).

Example:
    .venv/bin/python nnue/train.py --data data/gen1 --hidden 64 --epochs 30 \
        --out nnue/zimua.nnue --checkpoint nnue/zimua.pt
"""

import argparse
import glob
import hashlib
import math
import os
import struct
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Contract constants
# ----------------------------------------------------------------------------
NUM_FEATURES = 768
PAD = NUM_FEATURES          # padding index (zero row) for fixed-width index rows
MAX_PIECES = 32
QA = 255
QB = 64
SCALE = 400
FT_CLAMP = 32767.0 / QA     # round(w*QA) stays within int16
OUT_CLAMP = 1.98            # round(w*QB) <= 127
MAGIC = b"ZNN1"              # single output (B = 1)
MAGIC2 = b"ZNN2"             # B output buckets
MAGIC3 = b"ZNN3"             # king buckets (+ mirroring) and B output buckets
MAX_BUCKETS = 64
MAX_KING_BUCKETS = 64
CACHE_VERSION = 4            # 3: per-position "bucket" array; 4: "wk"/"bk" king squares
KING_BUCKET_CHOICES = (1, 4, 8, 16, 32)

# piece char -> (rel_color for WHITE perspective, piece type)
_PIECE = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}
# piece char -> base offset (rel_color*6+pt)*64 in WHITE perspective
_BASE = {c: (col * 6 + pt) * 64 for c, (col, pt) in _PIECE.items()}




# ----------------------------------------------------------------------------
# King buckets (HalfKA-style input layouts)
# ----------------------------------------------------------------------------
def _half_layout(n, rank, file):
    """Bucket of a perspective-relative king square on files a-d (file 0..3)
    for the predefined n-bucket layout."""
    if n == 4:
        if rank == 0:
            return 0 if file < 2 else 1
        return 2 if rank == 1 else 3
    if n == 8:
        if rank == 0:
            return file
        if rank == 1:
            return 4 if file < 2 else 5
        return 6 if rank <= 3 else 7
    if n == 16:
        if rank <= 1:
            return rank * 4 + file
        hi = 0 if file < 2 else 1
        if rank == 2:
            return 8 + hi
        if rank == 3:
            return 10 + hi
        return (12 if rank <= 5 else 14) + hi
    if n == 32:
        return rank * 4 + file
    raise ValueError("no predefined king-bucket layout for %d buckets" % n)


def king_layout(n):
    """(mirror, table) of the predefined --king-buckets n layout.  table has
    64 entries indexed by the post-mirror perspective-relative king square;
    the files e-h entries repeat their mirrored square (table[sq] ==
    table[sq ^ 7]) so the table is symmetric and always valid."""
    if n == 1:
        return 0, [0] * 64
    table = [0] * 64
    for sq in range(64):
        rank, file = sq >> 3, sq & 7
        table[sq] = _half_layout(n, rank, file if file < 4 else file ^ 7)
    assert sorted(set(table)) == list(range(n))
    return 1, table


# ----------------------------------------------------------------------------
# Data loading / preprocessing
# ----------------------------------------------------------------------------
def white_features(board_field):
    """White-perspective feature indices for the piece-placement FEN field."""
    out = []
    rank = 7
    f = 0
    base = _BASE
    for ch in board_field:
        if ch == "/":
            rank -= 1
            f = 0
        elif ch <= "9":
            f += ord(ch) - 48
        else:
            out.append(base[ch] + rank * 8 + f)
            f += 1
    return out


def raw_bucket(n):
    """Output bucket for a position with n pieces (both kings included),
    before clamping to the net's B: (n - 2) // 4, clamped to >= 0."""
    return max(0, (n - 2) // 4)


def bucket_of(n, nb):
    """Output bucket for n pieces in a net with nb buckets."""
    return min(raw_bucket(n), nb - 1)


def flip_features_np(w):
    """White-perspective index array -> black-perspective index array.

    (c*6+pt)*64 + sq  ->  ((1-c)*6+pt)*64 + (sq^56); PAD stays PAD.
    Works for numpy arrays and torch tensors of integer dtype.
    """
    blk = w // 64
    sq = w % 64
    flipped = ((blk + 6) % 12) * 64 + (sq ^ 56)
    if isinstance(w, torch.Tensor):
        return torch.where(w == PAD, w, flipped)
    return np.where(w == PAD, w, flipped)


def list_data_files(specs):
    files = []
    for spec in specs:
        if os.path.isdir(spec):
            files.extend(glob.glob(os.path.join(spec, "*.txt")))
        else:
            files.extend(p for p in glob.glob(spec) if os.path.isfile(p))
    files = sorted(set(os.path.abspath(p) for p in files))
    return files


def cache_key(files, args):
    """(set_id, key): set_id identifies the file list + options, key also
    covers the files' sizes/mtimes.  Caches are named train-<set_id>-<key>
    so a new cache for the same data set can replace its stale ones."""
    h = hashlib.sha1()
    h.update(("v%d|dedup=%d|max=%s|val=%r\n" % (
        CACHE_VERSION, int(args.dedup), args.max_positions, args.val_frac)).encode())
    for p in files:
        h.update(("%s\n" % p).encode())
    set_id = h.hexdigest()[:12]
    for p in files:
        st = os.stat(p)
        h.update(("%s|%d|%d\n" % (p, st.st_size, int(st.st_mtime_ns))).encode())
    return set_id, h.hexdigest()[:16]


def position_key(fen):
    """FEN without the halfmove/fullmove counters: board, side to move,
    castling, en passant.  Used for the train/val split and --dedup, so the
    same position reached at different move counts is one position."""
    return " ".join(fen.split()[:4])


def is_val_fen(fen, val_frac):
    """Deterministic, stable split by position hash (independent of file
    order and of the move counters)."""
    return (zlib.crc32(position_key(fen).encode()) % 100000) < \
        int(round(val_frac * 100000))


def parse_files(files, args):
    """Parse all files -> dict of numpy arrays (cached)."""
    t0 = time.time()
    dedup = args.dedup
    max_pos = args.max_positions
    # dedup: fen -> [score_sum, result_sum, count]
    seen = {}
    fens, scores, results = [], [], []
    bad = 0
    n = 0
    done = False
    for path in files:
        with open(path, "r") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(";")
                if len(parts) != 3:
                    bad += 1   # incl. a partially written last line
                    continue
                fen, s, r = parts
                try:
                    sc = int(s)
                    rs = float(r)
                except ValueError:
                    bad += 1
                    continue
                if dedup:
                    pk = position_key(fen)
                    e = seen.get(pk)
                    if e is None:
                        seen[pk] = [sc, rs, 1]
                        n += 1
                    else:
                        e[0] += sc
                        e[1] += rs
                        e[2] += 1
                else:
                    fens.append(fen)
                    scores.append(sc)
                    results.append(rs)
                    n += 1
                if max_pos and n >= max_pos:
                    done = True
                    break
        if done:
            break
    if dedup:
        fens = list(seen.keys())
        scores = [e[0] / e[2] for e in seen.values()]
        results = [e[1] / e[2] for e in seen.values()]
        dups = sum(e[2] - 1 for e in seen.values())
        del seen
    else:
        dups = 0

    N = len(fens)
    idx = np.full((N, MAX_PIECES), PAD, dtype=np.int16)
    cnt = np.zeros(N, dtype=np.int8)
    stm = np.zeros(N, dtype=np.int8)   # 1 = white to move
    wks = np.zeros(N, dtype=np.int8)   # white king sq64
    bks = np.zeros(N, dtype=np.int8)   # black king sq64
    WK, BK = _BASE["K"], _BASE["k"]
    val = np.zeros(N, dtype=bool)
    keep = np.ones(N, dtype=bool)
    vf = args.val_frac
    for i, fen in enumerate(fens):
        sp = fen.split(" ")
        try:
            feats = white_features(sp[0])
        except KeyError:
            keep[i] = False
            continue
        k = len(feats)
        if k > MAX_PIECES or len(sp) < 2:
            keep[i] = False
            continue
        kw = [x - WK for x in feats if WK <= x < WK + 64]
        kb_ = [x - BK for x in feats if BK <= x < BK + 64]
        if len(kw) != 1 or len(kb_) != 1:
            keep[i] = False      # needs exactly one king per side
            continue
        wks[i] = kw[0]
        bks[i] = kb_[0]
        idx[i, :k] = feats
        cnt[i] = k
        stm[i] = 1 if sp[1] == "w" else 0
        val[i] = is_val_fen(fen, vf)
    data = {
        "idx": idx,
        "cnt": cnt,
        "stm": stm,
        "score": np.asarray(scores, dtype=np.float32),
        "result": np.asarray(results, dtype=np.float32),   # white POV
        "val": val,
        # raw output bucket (n-2)//4 (0..7 for <= 32 pieces); the trainer
        # clamps it to --buckets - 1
        "bucket": np.maximum(0, (cnt.astype(np.int32) - 2) // 4).astype(np.int8),
        # king squares (sq64, absolute) for the king-bucketed inputs; the
        # trainer derives both perspectives' feature indices per batch
        "wk": wks,
        "bk": bks,
    }
    if not keep.all():
        bad += int((~keep).sum())
        data = {k: v[keep] for k, v in data.items()}
        fens = [f for f, kp in zip(fens, keep) if kp]
    # keep validation FENs (small) for the independent engine self-check
    vsel = np.nonzero(data["val"])[0][:2000]
    data["val_fen_rows"] = vsel.astype(np.int64)
    data["val_fens"] = np.array([fens[i] for i in vsel], dtype=object).astype(str)
    print("parsed %d positions (%d duplicates merged, %d bad lines) from %d files in %.1fs"
          % (len(data["stm"]), dups, bad, len(files), time.time() - t0), flush=True)
    return data


def load_dataset(args):
    files = list_data_files(args.data)
    if not files:
        sys.exit("no data files found for %r" % (args.data,))
    set_id, key = cache_key(files, args)
    cache_dir = args.cache_dir or os.path.join(os.path.dirname(files[0]), "cache")
    cache_path = os.path.join(cache_dir, "train-%s-%s.npz" % (set_id, key))
    if not args.no_cache and os.path.exists(cache_path):
        z = np.load(cache_path)
        data = {k: z[k] for k in z.files}
        print("loaded cache %s (%d positions)" % (cache_path, len(data["stm"])), flush=True)
        return data
    data = parse_files(files, args)
    if not args.no_cache:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = cache_path + ".tmp.npz"
        np.savez(tmp, **data)
        os.replace(tmp, cache_path)
        print("wrote cache %s" % cache_path, flush=True)
        # Drop stale caches of the same data set (e.g. written while
        # datagen was still appending); other data sets' caches are kept.
        for old in glob.glob(os.path.join(cache_dir, "train-%s-*.npz" % set_id)):
            if os.path.abspath(old) != os.path.abspath(cache_path):
                try:
                    os.remove(old)
                    print("removed stale cache %s" % old, flush=True)
                except OSError:
                    pass
    return data


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class ZimuaNet(torch.nn.Module):
    def __init__(self, hidden, buckets=1, king_buckets=1, layout=None):
        super().__init__()
        self.hidden = hidden
        self.buckets = buckets
        self.king_buckets = king_buckets
        # layout: (mirror, table) override, e.g. a ZNN3 source net's
        self.mirror, table = layout if layout is not None else king_layout(king_buckets)
        table = list(table)
        self.kb_table = table                                   # python list
        self._kb_t = torch.tensor(table, dtype=torch.long)      # not in state_dict
        self.num_features = king_buckets * NUM_FEATURES         # PAD row index
        # Quantization-aware training: the forward pass uses out_weight
        # rounded to the engine's 1/QB grid and (in _acc) the FT weights and
        # bias rounded to the 1/QA grid, with straight-through gradients.
        # Rounding only at export time biases the eval by ~10 cp once
        # neurons saturate, because out_weight is small (|w| ~ 0.2, i.e.
        # only ~15 grid steps) and the rounding errors of the active neurons
        # add up instead of cancelling.
        self.fake_quant = True
        # FT weights: row f = feature f = kb*768 + base (matches the ZNN1/2/3
        # row-major layout)
        self.ft_weight = torch.nn.Parameter(
            torch.randn(king_buckets * NUM_FEATURES, hidden) * 0.05)
        self.ft_bias = torch.nn.Parameter(torch.full((hidden,), 0.25))
        # Output layer: one 2H -> 1 weight set per material bucket.  All
        # buckets start identical, so a fresh B-bucket net computes the same
        # function as a fresh B = 1 net; they diverge during training.
        row = (torch.rand(2 * hidden) * 2 - 1) / math.sqrt(2 * hidden)
        self.out_weight = torch.nn.Parameter(row.repeat(buckets, 1))   # (B, 2H)
        self.out_bias = torch.nn.Parameter(torch.zeros(buckets))       # (B,)

    def _acc(self, idx):
        fw, fb = self.ft_weight, self.ft_bias
        if self.fake_quant:
            # FT weights/bias on the engine's 1/QA grid too (straight-through
            # gradient): otherwise the ~32 rounding errors summed into each
            # accumulator, times output weights of ~0.3 (warm-started or
            # well-trained nets), cost ~5 cp mean / 20-40 cp max.
            fw = fw + (torch.round(fw * QA) / QA - fw).detach()
            fb = fb + (torch.round(fb * QA) / QA - fb).detach()
        w = torch.cat([fw, fw.new_zeros(1, self.hidden)], 0)
        return F.embedding_bag(idx, w, mode="sum") + fb

    @property
    def plain(self):
        """True for today's 768-feature inputs (KB = 1, no mirroring)."""
        return self.king_buckets == 1 and not self.mirror

    def king_bucket(self, ksq_rel):
        """(kb, x) for perspective-relative king squares (N,) long:
        x = 7 where the board is mirrored for that perspective, else 0."""
        if self.mirror:
            x = ((ksq_rel & 7) >= 4).long() * 7
        else:
            x = torch.zeros_like(ksq_rel)
        return self._kb_t[ksq_rel ^ x], x

    def perspective_features(self, base, ksq_rel):
        """Final feature indices of one perspective from its base indices
        (N,32) long ((c*6+pt)*64 + sq_rel, PAD = 768 padded) and its own
        king square (N,) long in its relative coordinates."""
        if self.plain:
            return base
        kb, x = self.king_bucket(ksq_rel)
        f = (kb * NUM_FEATURES).unsqueeze(1) + (base ^ x.unsqueeze(1))
        return torch.where(base == PAD, torch.full_like(base, self.num_features), f)

    def stm_king_bucket(self, stm, wk, bk):
        """King bucket of the side to move's perspective, (N,) long."""
        ksq = torch.where(stm > 0.5, wk.long(), bk.long() ^ 56)
        return self.king_bucket(ksq)[0]

    def forward(self, widx, stm, bucket=None, wk=None, bk=None):
        """widx: (N,32) long white-perspective base indices (PAD padded);
        stm: (N,) float 1.0 = white to move; bucket: (N,) long output
        bucket in [0, B) (None = all 0); wk/bk: (N,) white/black king sq64
        (needed only with king buckets / mirroring). Returns (N,) output
        units (cp = out*400) from the side to move's perspective."""
        bidx = flip_features_np(widx)
        if not self.plain:
            widx = self.perspective_features(widx, wk.long())
            bidx = self.perspective_features(bidx, bk.long() ^ 56)
        aw = self._acc(widx)
        ab = self._acc(bidx)
        s = stm.unsqueeze(1)
        us = s * aw + (1 - s) * ab
        them = s * ab + (1 - s) * aw
        h = torch.cat([us.clamp(0, 1), them.clamp(0, 1)], 1)
        ow = self.out_weight
        if self.fake_quant:
            ow = ow + (torch.round(ow * QB) / QB - ow).detach()
        if self.buckets == 1:
            return h @ ow[0] + self.out_bias[0]
        if bucket is None:
            bucket = torch.zeros(h.shape[0], dtype=torch.long)
        return (h * ow.index_select(0, bucket)).sum(1) + \
            self.out_bias.index_select(0, bucket)

    @torch.no_grad()
    def clamp_(self):
        self.ft_weight.clamp_(-FT_CLAMP, FT_CLAMP)
        self.ft_bias.clamp_(-FT_CLAMP, FT_CLAMP)
        self.out_weight.clamp_(-OUT_CLAMP, OUT_CLAMP)


def targets(score, result, stm, lam, K):
    result_stm = torch.where(stm > 0.5, result, 1 - result)
    return lam * result_stm + (1 - lam) * torch.sigmoid(score / K)


# ----------------------------------------------------------------------------
# Export / self-check
# ----------------------------------------------------------------------------
def quantize(model):
    ftw = torch.round(model.ft_weight.detach() * QA).to(torch.int64).numpy()
    ftb = torch.round(model.ft_bias.detach() * QA).to(torch.int64).numpy()
    ow = torch.round(model.out_weight.detach() * QB).to(torch.int64).numpy()   # (B, 2H)
    ob = [int(round(float(b) * QA * QB)) for b in model.out_bias.detach()]
    for name, a, lim in (("ft_weight", ftw, 32767), ("ft_bias", ftb, 32767),
                         ("out_weight", ow, 32767)):
        if a.min() < -lim or a.max() > lim:
            raise ValueError("%s out of int16 range" % name)
    if not all(-2**31 <= b < 2**31 for b in ob):
        raise ValueError("out_bias out of int32 range")
    return ftw, ftb, ow, ob


def net_format(B, KB, mirror):
    if KB > 1 or mirror:
        return "ZNN3"
    return "ZNN1" if B == 1 else "ZNN2"


def export_net(model, path):
    """Write ZNN1 (one bucket; byte-identical to the pre-bucket format),
    ZNN2 (B > 1 buckets) or ZNN3 (king buckets / mirroring).  Returns the
    file size."""
    H = model.hidden
    B = model.buckets
    KB = model.king_buckets
    ftw, ftb, ow, ob = quantize(model)
    if net_format(B, KB, model.mirror) == "ZNN3":
        table = model.kb_table
        assert len(table) == 64 and all(0 <= t < KB for t in table)
        blob = b"".join([
            MAGIC3,
            struct.pack("<iiiB", H, B, KB, int(model.mirror)),
            bytes(table),
            ftw.astype("<i2").tobytes(),     # (KB*768, H) row-major: f*H + j
            ftb.astype("<i2").tobytes(),
            ow.astype("<i2").tobytes(),      # (B, 2H) row-major: b*2H + k
            struct.pack("<%di" % B, *ob),
        ])
        assert len(blob) == 81 + 2 * (KB * 768 * H + H + 2 * H * B) + 4 * B
    elif B == 1:
        blob = b"".join([
            MAGIC,
            struct.pack("<i", H),
            ftw.astype("<i2").tobytes(),     # (768, H) row-major: f*H + j
            ftb.astype("<i2").tobytes(),
            ow[0].astype("<i2").tobytes(),
            struct.pack("<i", ob[0]),
        ])
        assert len(blob) == 4 + 4 + 2 * (768 * H + H + 2 * H) + 4
    else:
        blob = b"".join([
            MAGIC2,
            struct.pack("<ii", H, B),
            ftw.astype("<i2").tobytes(),
            ftb.astype("<i2").tobytes(),
            ow.astype("<i2").tobytes(),      # (B, 2H) row-major: b*2H + k
            struct.pack("<%di" % B, *ob),
        ])
        assert len(blob) == 12 + 2 * (768 * H + H + 2 * H * B) + 4 * B
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(blob)
    os.replace(tmp, path)
    return len(blob)


# --- pure-python (stdlib) reference of the engine formula -------------------
def load_net_stdlib(path):
    """Stdlib loader for ZNN1, ZNN2 and ZNN3.  Returns
    (H, B, ftw, ftb, ow, ob, KB, mirror, table) with ftw a list of KB*768
    rows of H ints, ow a list of B lists of 2H ints, ob a list of B ints,
    table the 64-entry king bucket table (all 0 for ZNN1/ZNN2)."""
    from array import array
    with open(path, "rb") as fh:
        blob = fh.read()
    magic = blob[:4]
    KB, mirror, table = 1, 0, [0] * 64
    if magic == MAGIC:
        H = struct.unpack_from("<i", blob, 4)[0]
        B, hdr = 1, 8
    elif magic == MAGIC2:
        H, B = struct.unpack_from("<ii", blob, 4)
        hdr = 12
        if not 1 <= B <= MAX_BUCKETS:
            raise ValueError("bad bucket count %d" % B)
    elif magic == MAGIC3:
        if len(blob) < 81:
            raise ValueError("truncated ZNN3 header")
        H, B, KB, mirror = struct.unpack_from("<iiiB", blob, 4)
        table = list(blob[17:81])
        hdr = 81
        if not 1 <= B <= MAX_BUCKETS:
            raise ValueError("bad bucket count %d" % B)
        if not 1 <= KB <= MAX_KING_BUCKETS:
            raise ValueError("bad king bucket count %d" % KB)
        if mirror not in (0, 1):
            raise ValueError("bad mirror flag %d" % mirror)
        if max(table) >= KB:
            raise ValueError("king bucket table entry >= KB")
    else:
        raise ValueError("bad magic")
    if not 1 <= H <= 4096:
        raise ValueError("bad hidden size %d" % H)
    n16 = KB * 768 * H + H + 2 * H * B
    expect = hdr + 2 * n16 + 4 * B
    if len(blob) != expect:
        raise ValueError("bad length %d != %d" % (len(blob), expect))
    a = array("h")
    a.frombytes(blob[hdr:hdr + 2 * n16])
    if sys.byteorder != "little":
        a.byteswap()
    a = a.tolist()
    ftw = [a[f * H:(f + 1) * H] for f in range(KB * 768)]
    off = KB * 768 * H
    ftb = a[off:off + H]
    off += H
    ow = [a[off + b * 2 * H:off + (b + 1) * 2 * H] for b in range(B)]
    ob = list(struct.unpack_from("<%di" % B, blob, hdr + 2 * n16))
    return H, B, ftw, ftb, ow, ob, KB, mirror, table


def engine_eval_fen(net, fen):
    """Independent stdlib re-implementation of the engine NNUE eval
    (ZNN1/ZNN2/ZNN3: king bucket + mirroring per perspective)."""
    H, B, ftw, ftb, ows, obs, KB, mirror, table = net
    board, side = fen.split()[:2]
    pieces = []          # (is_white, pt, sq64)
    rank, f = 7, 0
    for ch in board:
        if ch == "/":
            rank -= 1
            f = 0
            continue
        if ch.isdigit():
            f += int(ch)
            continue
        pieces.append((ch.isupper(), "pnbrqk".index(ch.lower()), rank * 8 + f))
        f += 1
    npieces = len(pieces)
    wk = [sq for w, pt, sq in pieces if w and pt == 5][0]
    bk = [sq for w, pt, sq in pieces if not w and pt == 5][0]

    def persp(ksq_rel):
        x = 7 if (mirror and ksq_rel % 8 >= 4) else 0
        return table[ksq_rel ^ x] * 768, x

    offw, xw = persp(wk)          # white perspective: sq_rel = sq64
    offb, xb = persp(bk ^ 56)     # black perspective: sq_rel = sq64 ^ 56
    accw = list(ftb)
    accb = list(ftb)
    for white, pt, sq in pieces:
        fw = offw + ((0 if white else 1) * 6 + pt) * 64 + (sq ^ xw)
        fb = offb + ((0 if not white else 1) * 6 + pt) * 64 + ((sq ^ 56) ^ xb)
        rw, rb = ftw[fw], ftw[fb]
        for j in range(H):
            accw[j] += rw[j]
            accb[j] += rb[j]
    bk = min(max(0, (npieces - 2) // 4), B - 1)
    ow, ob = ows[bk], obs[bk]
    us, them = (accw, accb) if side == "w" else (accb, accw)
    s = ob
    for j in range(H):
        v = us[j]
        v = 0 if v < 0 else (QA if v > QA else v)
        s += v * ow[j]
        v = them[j]
        v = 0 if v < 0 else (QA if v > QA else v)
        s += v * ow[H + j]
    num = s * SCALE
    den = QA * QB
    cp = num // den if num >= 0 else -((-num) // den)   # truncate toward zero
    return max(-20000, min(20000, cp))                   # engine clamp


def select_check_rows(data, n, nb, model=None):
    """Indices into val_fens for the self-check: the first n, plus up to 10
    per output bucket (so sparse endgame buckets are covered too) and, for
    king-bucketed nets, up to 10 per (white king half, black king half)
    combination (files a-d / e-h) and per side-to-move king bucket."""
    k = len(data["val_fens"])
    sel = list(range(min(n, k)))
    have = set(sel)

    def add(mask):
        extra = [int(i) for i in np.nonzero(mask)[0][:10] if int(i) not in have]
        sel.extend(extra)
        have.update(extra)

    rows = data["val_fen_rows"]
    if nb > 1 and k:
        bk = np.minimum(data["bucket"][rows].astype(np.int64), nb - 1)
        for b in range(nb):
            add(bk == b)
    if model is not None and not model.plain and k:
        wk = data["wk"][rows].astype(np.int64)
        bk = data["bk"][rows].astype(np.int64)
        for hw in (0, 1):
            for hb in (0, 1):
                add((((wk & 7) >= 4) == hw) & (((bk & 7) >= 4) == hb))
        with torch.no_grad():
            skb = model.stm_king_bucket(torch.from_numpy(data["stm"][rows].astype(np.float32)),
                                        torch.from_numpy(wk), torch.from_numpy(bk)).numpy()
        for b in range(model.king_buckets):
            add(skb == b)
    return sel


def self_check(model, path, data, n=200):
    net = load_net_stdlib(path)
    if net[1] != model.buckets or net[0] != model.hidden or \
            net[6] != model.king_buckets or net[7] != model.mirror or \
            net[8] != model.kb_table:
        raise ValueError("exported file H/B/KB/mirror/table mismatch")
    sel = select_check_rows(data, n, model.buckets, model)
    fens = [str(data["val_fens"][i]) for i in sel]
    rows = data["val_fen_rows"][sel] if sel else data["val_fen_rows"][:0]
    if not fens:
        print("self-check: no validation FENs available; skipped")
        return None
    with torch.no_grad():
        idx = torch.from_numpy(data["idx"][rows].astype(np.int64))
        stm = torch.from_numpy(data["stm"][rows].astype(np.float32))
        bkt = torch.from_numpy(np.minimum(data["bucket"][rows].astype(np.int64),
                                          model.buckets - 1))
        wk = torch.from_numpy(data["wk"][rows].astype(np.int64))
        bk = torch.from_numpy(data["bk"][rows].astype(np.int64))
        fcp = (model(idx, stm, bkt, wk, bk) * SCALE).numpy()
    diffs = []
    for fen, fc in zip(fens, fcp):
        ic = engine_eval_fen(net, fen)
        diffs.append(abs(ic - float(fc)))
    # symmetry check: colour-flipped position must give the same stm eval
    asym = 0
    for fen in fens[:50] + fens[n:]:
        asym = max(asym, abs(engine_eval_fen(net, fen) - engine_eval_fen(net, mirror_fen(fen))))
    mx, mean = max(diffs), sum(diffs) / len(diffs)
    used = sorted(set(min(raw_bucket(sum(c.isalpha() for c in f.split()[0])),
                          net[1] - 1) for f in fens))
    fmt = net_format(net[1], net[6], net[7])
    if fmt == "ZNN3":
        fmt = "ZNN3 B=%d KB=%d mirror=%d" % (net[1], net[6], net[7])
        wkr = data["wk"][rows].astype(np.int64)
        bkr = data["bk"][rows].astype(np.int64)
        halves = sorted(set(("ae"[int((w & 7) >= 4)] + "ae"[int((b & 7) >= 4)])
                            for w, b in zip(wkr, bkr)))
        with torch.no_grad():
            skb = model.stm_king_bucket(stm, torch.from_numpy(wkr),
                                        torch.from_numpy(bkr)).numpy()
        extra = "; king halves (w,b) %s; stm king buckets %d/%d" % (
            "/".join(halves), len(set(skb.tolist())), net[6])
    else:
        if fmt == "ZNN2":
            fmt = "ZNN2 B=%d" % net[1]
        extra = ""
    print("self-check (%d val positions, %s, buckets covered %s%s): float-vs-int cp "
          "max |diff| %.2f, mean %.2f; mirror asymmetry max %d cp"
          % (len(diffs), fmt, used, extra, mx, mean, asym))
    return mx, mean, asym


def mirror_fen(fen):
    """Colour-flip a FEN (swap colours, mirror ranks, flip side to move)."""
    sp = fen.split()
    board = "/".join(r.swapcase() for r in reversed(sp[0].split("/")))
    side = "b" if sp[1] == "w" else "w"
    return board + " " + side + " - - 0 1"


# ----------------------------------------------------------------------------
# Warm start (--init-from)
# ----------------------------------------------------------------------------
def load_source_net(path):
    """Float weights of an existing net for --init-from: a ZNN1/ZNN2/ZNN3
    file (dequantized: ft/QA, out_w/QB, out_b/(QA*QB)) or a .pt checkpoint
    of this trainer.  Returns a dict with ft (KB*768, H), ft_bias (H,),
    out_weight (B, 2H), out_bias (B,), hidden, buckets, king_buckets,
    mirror, table."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic in (MAGIC, MAGIC2, MAGIC3):
        H, B, ftw, ftb, ow, ob, KB, mirror, table = load_net_stdlib(path)
        f64 = torch.float64
        src = {
            "ft": (torch.tensor(ftw, dtype=f64) / QA).float(),
            "ft_bias": (torch.tensor(ftb, dtype=f64) / QA).float(),
            "out_weight": (torch.tensor(ow, dtype=f64) / QB).float(),
            "out_bias": (torch.tensor(ob, dtype=f64) / (QA * QB)).float(),
            "kind": net_format(B, KB, mirror),
        }
    else:
        ck = torch.load(path, map_location="cpu")
        if not isinstance(ck, dict) or "model" not in ck:
            raise ValueError("%s is neither a ZNN1/ZNN2/ZNN3 net nor a train.py "
                             "checkpoint" % path)
        sd = ck["model"]
        ow = sd["out_weight"]
        if ow.dim() == 1:
            ow = ow.unsqueeze(0)
        KB = int(ck.get("king_buckets", 1))
        mirror, table = (ck["layout"] if "layout" in ck else king_layout(KB))
        H = int(sd["ft_weight"].shape[1])
        B = int(ow.shape[0])
        src = {
            "ft": sd["ft_weight"].float(),
            "ft_bias": sd["ft_bias"].float(),
            "out_weight": ow.float(),
            "out_bias": sd["out_bias"].reshape(-1).float(),
            "kind": "checkpoint",
        }
    src.update(hidden=H, buckets=B, king_buckets=KB, mirror=int(mirror),
               table=list(table))
    if src["ft"].shape[0] != KB * NUM_FEATURES:
        raise ValueError("%s: FT has %d rows, expected %d"
                         % (path, src["ft"].shape[0], KB * NUM_FEATURES))
    return src


@torch.no_grad()
def init_from_source(model, src):
    """Copy a source net into model.  A 768-feature source (KB = 1, no
    mirroring) is copied into EVERY king bucket (rows permuted by ^7 when
    the model mirrors, see below); a king-bucketed source
    must have the model's exact layout.  A single output layer is
    broadcast to all output buckets; otherwise B must match."""
    if src["hidden"] != model.hidden:
        raise ValueError("source net has H=%d but --hidden is %d"
                         % (src["hidden"], model.hidden))
    if src["king_buckets"] == 1 and not src["mirror"]:
        ft = src["ft"]
        if model.mirror:
            # A mirrored perspective (own king on files e-h, the large
            # majority of real positions) reads row base^7 for a piece on
            # base, so copy the source's rows permuted by ^7: those
            # perspectives then reproduce the source net exactly and only
            # the kings on a-d are approximated.
            ft = ft[torch.arange(768) ^ 7]
        model.ft_weight.copy_(ft.repeat(model.king_buckets, 1))
    elif (src["king_buckets"], src["mirror"], src["table"]) == \
            (model.king_buckets, model.mirror, model.kb_table):
        model.ft_weight.copy_(src["ft"])
    else:
        raise ValueError("source net has %d king buckets (mirror %d) with a "
                         "different layout than --king-buckets %d; only a "
                         "768-feature net (ZNN1/ZNN2) or a net with the same "
                         "layout can be used"
                         % (src["king_buckets"], src["mirror"], model.king_buckets))
    model.ft_bias.copy_(src["ft_bias"])
    sb = src["buckets"]
    if sb == model.buckets:
        model.out_weight.copy_(src["out_weight"])
        model.out_bias.copy_(src["out_bias"])
    elif sb == 1:
        model.out_weight.copy_(src["out_weight"].repeat(model.buckets, 1))
        model.out_bias.copy_(src["out_bias"].repeat(model.buckets))
    else:
        raise ValueError("source net has %d output buckets; --buckets must be "
                         "%d (or the source must have 1 output bucket, which "
                         "is broadcast)" % (sb, sb))


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def evaluate(model, tensors, rows, args, per_bucket=False):
    """Validation loss and cp statistics.  per_bucket=True returns
    ((counts, losses) per output bucket, (counts, losses) per side-to-move
    king bucket) instead."""
    idx_all, stm_all, score_all, res_all, bkt_all, wk_all, bk_all = tensors
    model.eval()
    tot, n = 0.0, 0
    nb = model.buckets
    nkb = model.king_buckets
    bsum = torch.zeros(nb, dtype=torch.float64)
    bcnt = torch.zeros(nb, dtype=torch.float64)
    ksum = torch.zeros(nkb, dtype=torch.float64)
    kcnt = torch.zeros(nkb, dtype=torch.float64)
    preds, scs = [], []
    with torch.no_grad():
        for s in range(0, len(rows), args.batch_size):
            r = rows[s:s + args.batch_size]
            idx = idx_all[r].long()
            stm = stm_all[r]
            sc = score_all[r]
            bk = bkt_all[r].long()
            wk_, bk_ = wk_all[r], bk_all[r]
            out = model(idx, stm, bk, wk_, bk_)
            t = targets(sc, res_all[r], stm, args.wdl, args.scale)
            p = torch.sigmoid(out * SCALE / (args.scale * args.cp_scale))
            le = (p - t).abs() ** args.power
            tot += float(le.sum())
            if per_bucket:
                bsum.index_add_(0, bk, le.double())
                bcnt.index_add_(0, bk, torch.ones_like(le, dtype=torch.float64))
                kk = model.stm_king_bucket(stm, wk_, bk_)
                ksum.index_add_(0, kk, le.double())
                kcnt.index_add_(0, kk, torch.ones_like(le, dtype=torch.float64))
            n += len(r)
            preds.append(out * SCALE / args.cp_scale)  # back on the label scale
            scs.append(sc)
    model.train()
    if per_bucket:
        def avg(sm, cn):
            return cn.long().tolist(), [float(a / c) if c else float("nan")
                                        for a, c in zip(sm, cn)]
        return avg(bsum, bcnt), avg(ksum, kcnt)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    pc = torch.cat(preds)
    sc = torch.cat(scs)
    nz = sc != 0
    sign = float((torch.sign(pc[nz]) == torch.sign(sc[nz])).float().mean()) if nz.any() else float("nan")
    if n > 1:
        corr = float(torch.corrcoef(torch.stack([pc, sc]))[0, 1])
    else:
        corr = float("nan")
    mae = float((pc - sc).abs().clamp(max=2000).mean())
    return tot / n, sign, corr, mae


def tensors_for(model, tensors, data, args):
    """The training tensors with the output bucket column clamped to
    model.buckets - 1 (for a reference model with a different B)."""
    if model.buckets == args.buckets:
        return tensors
    t = list(tensors)
    t[4] = torch.from_numpy(np.minimum(data["bucket"].astype(np.int64), model.buckets - 1))
    return tuple(t)


def print_king_bucket_table(model, cnts, losses):
    """Compact per-king-bucket validation table (side to move's
    perspective), with each bucket's squares (files a-d after mirroring)."""
    sqs = [[] for _ in range(model.king_buckets)]
    for sq in range(64):
        if model.mirror and (sq & 7) >= 4:
            continue
        sqs[model.kb_table[sq]].append("abcdefgh"[sq & 7] + str((sq >> 3) + 1))
    total = max(1, sum(cnts))
    print("val per king bucket (side to move's king, own-side relative%s: "
          "positions, share, loss):" % (", mirrored to files a-d" if model.mirror else ""))
    cells = []
    for b in range(model.king_buckets):
        name = sqs[b][0] if len(sqs[b]) == 1 else "%s-%s" % (sqs[b][0], sqs[b][-1])
        cells.append("kb%-2d %-5s %7d %5.1f%% %s" % (
            b, name, cnts[b], 100.0 * cnts[b] / total,
            ("%.5f" % losses[b]) if cnts[b] else "   -   "))
    for i in range(0, len(cells), 4):
        print("  " + "  |  ".join(cells[i:i + 4]))
    empty = [b for b in range(model.king_buckets) if cnts[b] < 20]
    if empty:
        print("  note: king buckets %s have < 20 validation positions "
              "(little training data)" % empty)


def main():
    ap = argparse.ArgumentParser(description="Train the Zimua NNUE")
    ap.add_argument("--data", nargs="+", default=["data/gen1"],
                    help="data dir(s) and/or glob(s); all *.txt are read")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--buckets", type=int, default=1,
                    help="output buckets selected by piece count, "
                         "bucket = min((pieces-2)//4, B-1); 1 = single output "
                         "(exports ZNN1), >1 exports ZNN2")
    ap.add_argument("--king-buckets", type=int, default=1, choices=KING_BUCKET_CHOICES,
                    help="king-bucketed inputs (HalfKA-style): the FT has one "
                         "768-row block per bucket of the perspective's own "
                         "king square, with left-right mirroring when > 1 "
                         "(exports ZNN3). 1 = plain 768 inputs (ZNN1/ZNN2)")
    ap.add_argument("--init-from", default=None,
                    help="warm start from a ZNN1/ZNN2/ZNN3 net or a .pt "
                         "checkpoint: its FT is copied into every king bucket "
                         "and a single output layer into every output bucket")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.05,
                    help="cosine schedule floor as a fraction of --lr")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--no-qat", action="store_true",
                    help="train the output layer in plain float (default: "
                         "fake-quantize it to the 1/QB grid and the FT to 1/QA, "
                         "see ZimuaNet)")
    ap.add_argument("--wdl", type=float, default=0.3,
                    help="lambda: weight of game result in the target")
    ap.add_argument("--scale", type=float, default=400.0, help="K in sigmoid(cp/K)")
    ap.add_argument("--cp-scale", type=float, default=1.0,
                    help="the net outputs label_cp * this (default 1.0). Zimua's "
                         "search margins were tuned for its hand-crafted eval, "
                         "whose scores are smaller than Stockfish's; see "
                         "nnue/README.md")
    ap.add_argument("--power", type=float, default=2.0, help="loss exponent (2 = MSE, 2.5 variant)")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "zimua.nnue"))
    ap.add_argument("--checkpoint", default=None, help=".pt path for float weights")
    ap.add_argument("--resume", default=None, help="start from a .pt checkpoint")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dedup", action="store_true", help="merge identical positions, ignoring move counters (mean score/result)")
    ap.add_argument("--cache-dir", default=None, help="default: <first data dir>/cache")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--check-positions", type=int, default=200)
    args = ap.parse_args()
    if args.init_from and args.resume:
        sys.exit("use either --resume or --init-from, not both")
    if not 1 <= args.buckets <= MAX_BUCKETS:
        sys.exit("--buckets must be in 1..%d" % MAX_BUCKETS)
    if args.buckets > 8:
        print("warning: --buckets %d > 8: buckets 8..%d are never selected "
              "by a legal position (at most 32 pieces) and stay untrained"
              % (args.buckets, args.buckets - 1), flush=True)

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_dataset(args)
    N = len(data["stm"])
    val_mask = data["val"]
    train_rows = np.nonzero(~val_mask)[0]
    val_rows = np.nonzero(val_mask)[0]
    if args.king_buckets == 1:
        print("train %d  val %d  buckets %d" % (len(train_rows), len(val_rows), args.buckets),
              flush=True)
    else:
        print("train %d  val %d  buckets %d  king buckets %d (mirrored)"
              % (len(train_rows), len(val_rows), args.buckets, args.king_buckets),
              flush=True)
    if len(train_rows) == 0:
        sys.exit("no training positions")

    tensors = (
        torch.from_numpy(data["idx"]),                         # int16, converted per batch
        torch.from_numpy(data["stm"].astype(np.float32)),
        torch.from_numpy(data["score"].astype(np.float32)),
        torch.from_numpy(data["result"].astype(np.float32)),
        torch.from_numpy(np.minimum(data["bucket"].astype(np.int64), args.buckets - 1)),
        torch.from_numpy(data["wk"]),                          # int8, converted per batch
        torch.from_numpy(data["bk"]),
    )
    idx_all, stm_all, score_all, res_all, bkt_all, wk_all, bk_all = tensors

    model = ZimuaNet(args.hidden, args.buckets, args.king_buckets)
    model.fake_quant = not args.no_qat
    if args.init_from:
        try:
            src = load_source_net(args.init_from)
            init_from_source(model, src)
        except (ValueError, OSError) as e:
            sys.exit("--init-from: %s" % e)
        if src["king_buckets"] == 1 and not src["mirror"]:
            ftmsg = "FT copied into %d king bucket(s)%s" % (
                model.king_buckets,
                " (file-mirrored for kings on e-h)" if model.mirror else "")
        else:
            ftmsg = "FT copied (same %d-bucket layout)" % src["king_buckets"]
        print("initialized from %s (%s, H=%d, B=%d, KB=%d): %s, output layer %s"
              % (args.init_from, src["kind"], src["hidden"], src["buckets"],
                 src["king_buckets"], ftmsg,
                 "broadcast to %d buckets" % args.buckets
                 if src["buckets"] != args.buckets else "copied"), flush=True)
        if not model.plain or src["buckets"] != args.buckets:
            # The source net itself on the same validation split (as a float
            # model with its own input layout), for comparison with epoch 0.
            ref = ZimuaNet(src["hidden"], src["buckets"], src["king_buckets"],
                           layout=(src["mirror"], src["table"]))
            ref.fake_quant = model.fake_quant
            init_from_source(ref, src)
            rvl, rsign, rcorr, rmae = evaluate(ref, tensors_for(ref, tensors, data, args),
                                               val_rows, args)
            print("source net:  val loss %.6f  sign %.3f  corr %.3f  mae %.0fcp"
                  % (rvl, rsign, rcorr, rmae), flush=True)
            del ref
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        if ck.get("hidden") != args.hidden:
            sys.exit("checkpoint hidden=%s != --hidden %d" % (ck.get("hidden"), args.hidden))
        if int(ck.get("king_buckets", 1)) != args.king_buckets:
            sys.exit("checkpoint has %s king buckets != --king-buckets %d (use "
                     "--init-from to warm-start a different layout)"
                     % (ck.get("king_buckets", 1), args.king_buckets))
        sd = dict(ck["model"])
        # Pre-bucket checkpoints store out_weight (2H,) and out_bias (1,).
        if sd["out_weight"].dim() == 1:
            sd["out_weight"] = sd["out_weight"].unsqueeze(0)
        ckb = sd["out_weight"].shape[0]
        if ckb != args.buckets:
            if ckb != 1:
                sys.exit("checkpoint has %d output buckets != --buckets %d"
                         % (ckb, args.buckets))
            # single-output checkpoint: copy its output layer to every bucket
            sd["out_weight"] = sd["out_weight"].repeat(args.buckets, 1)
            sd["out_bias"] = sd["out_bias"].reshape(1).repeat(args.buckets)
            print("broadcast the checkpoint's single output layer to %d buckets"
                  % args.buckets)
        model.load_state_dict(sd)
        print("resumed from %s" % args.resume)
    model.clamp_()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_rows) / args.batch_size))
    total_steps = max(1, steps_per_epoch * args.epochs)
    lr_min = args.lr * args.lr_min_frac

    def lr_at(step):
        return lr_min + 0.5 * (args.lr - lr_min) * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))

    vl, sign, corr, mae = evaluate(model, tensors, val_rows, args)
    print("epoch 0: val loss %.6f  sign %.3f  corr %.3f  mae %.0fcp" % (vl, sign, corr, mae), flush=True)
    step = 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        perm = torch.from_numpy(train_rows[np.random.permutation(len(train_rows))])
        tot, n = 0.0, 0
        for s in range(0, len(perm), args.batch_size):
            r = perm[s:s + args.batch_size]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            idx = idx_all[r].long()
            stm = stm_all[r]
            out = model(idx, stm, bkt_all[r], wk_all[r], bk_all[r])
            t = targets(score_all[r], res_all[r], stm, args.wdl, args.scale)
            p = torch.sigmoid(out * SCALE / (args.scale * args.cp_scale))
            loss = ((p - t).abs() ** args.power).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.clamp_()
            tot += loss.item() * len(r)
            n += len(r)
            step += 1
        vl, sign, corr, mae = evaluate(model, tensors, val_rows, args)
        print("epoch %d: train loss %.6f  val loss %.6f  sign %.3f  corr %.3f  mae %.0fcp  "
              "lr %.2e  %.1fs" % (ep, tot / max(1, n), vl, sign, corr, mae, lr_at(step),
                                  time.time() - t0), flush=True)
        if args.checkpoint:
            torch.save({"model": model.state_dict(), "hidden": args.hidden,
                        "buckets": args.buckets, "king_buckets": args.king_buckets,
                        "layout": (model.mirror, model.kb_table), "epoch": ep,
                        "args": vars(args)}, args.checkpoint)

    model.eval()
    (cnts, losses), (kcnts, klosses) = evaluate(model, tensors, val_rows, args,
                                                per_bucket=True)
    print("val per bucket (pieces: positions, loss):")
    for b in range(args.buckets):
        lo = 2 + 4 * b
        if lo > 32:
            print("  bucket %d (unreachable: needs > 32 pieces)" % b)
            continue
        hi = "32" if b == args.buckets - 1 else str(min(lo + 3, 32))
        print("  bucket %d (%2d-%-2s): %7d  %s" % (
            b, lo, hi, cnts[b], ("%.6f" % losses[b]) if cnts[b] else "-"))
    if not model.plain:
        print_king_bucket_table(model, kcnts, klosses)
    size = export_net(model, args.out)
    fmt = net_format(args.buckets, model.king_buckets, model.mirror)
    if fmt == "ZNN3":
        print("exported %s (%d bytes, ZNN3, H=%d, B=%d, KB=%d, mirror=%d)" % (
            args.out, size, args.hidden, args.buckets, model.king_buckets, model.mirror))
    else:
        print("exported %s (%d bytes, %s, H=%d, B=%d)" % (
            args.out, size, fmt, args.hidden, args.buckets))
    res = self_check(model, args.out, data, args.check_positions)
    if res is not None:
        mx, mean, asym = res
        if mx > 25 or mean > 5 or asym != 0:
            print("FAILED: self-check exceeded tolerance (max diff > 25cp, mean > 5cp, or asymmetric)")
            sys.exit(2)
        print("self-check OK")


if __name__ == "__main__":
    main()
