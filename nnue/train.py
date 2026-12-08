#!/usr/bin/env python3
"""Zimua NNUE trainer.

Trains a (768 -> H)x2 -> 1 network on self-play data produced by
nnue/datagen.py and exports it in the quantized "ZNN1" format read by the
engine (main.py).  See nnue/README.md for the full contract.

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
MAGIC = b"ZNN1"
CACHE_VERSION = 2

# piece char -> (rel_color for WHITE perspective, piece type)
_PIECE = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}
# piece char -> base offset (rel_color*6+pt)*64 in WHITE perspective
_BASE = {c: (col * 6 + pt) * 64 for c, (col, pt) in _PIECE.items()}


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
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        # Quantization-aware training of the output layer: the forward pass
        # uses out_weight rounded to the engine's 1/QB grid (straight-through
        # gradient). Rounding only at export time biases the eval by ~10 cp
        # once neurons saturate, because out_weight is small (|w| ~ 0.2, i.e.
        # only ~15 grid steps) and the rounding errors of the active neurons
        # add up instead of cancelling.
        self.fake_quant = True
        # FT weights: row f = feature f (matches ZNN1 row-major layout)
        self.ft_weight = torch.nn.Parameter(torch.randn(NUM_FEATURES, hidden) * 0.05)
        self.ft_bias = torch.nn.Parameter(torch.full((hidden,), 0.25))
        self.out_weight = torch.nn.Parameter(
            (torch.rand(2 * hidden) * 2 - 1) / math.sqrt(2 * hidden))
        self.out_bias = torch.nn.Parameter(torch.zeros(1))

    def _acc(self, idx):
        w = torch.cat([self.ft_weight, self.ft_weight.new_zeros(1, self.hidden)], 0)
        return F.embedding_bag(idx, w, mode="sum") + self.ft_bias

    def forward(self, widx, stm):
        """widx: (B,32) long white-perspective indices (PAD padded);
        stm: (B,) float 1.0 = white to move. Returns (B,) output units
        (cp = out*400) from the side to move's perspective."""
        bidx = flip_features_np(widx)
        aw = self._acc(widx)
        ab = self._acc(bidx)
        s = stm.unsqueeze(1)
        us = s * aw + (1 - s) * ab
        them = s * ab + (1 - s) * aw
        h = torch.cat([us.clamp(0, 1), them.clamp(0, 1)], 1)
        ow = self.out_weight
        if self.fake_quant:
            ow = ow + (torch.round(ow * QB) / QB - ow).detach()
        return h @ ow + self.out_bias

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
    ow = torch.round(model.out_weight.detach() * QB).to(torch.int64).numpy()
    ob = int(round(float(model.out_bias.detach()[0]) * QA * QB))
    for name, a, lim in (("ft_weight", ftw, 32767), ("ft_bias", ftb, 32767),
                         ("out_weight", ow, 32767)):
        if a.min() < -lim or a.max() > lim:
            raise ValueError("%s out of int16 range" % name)
    if not (-2**31 <= ob < 2**31):
        raise ValueError("out_bias out of int32 range")
    return ftw, ftb, ow, ob


def export_znn1(model, path):
    H = model.hidden
    ftw, ftb, ow, ob = quantize(model)
    blob = b"".join([
        MAGIC,
        struct.pack("<i", H),
        ftw.astype("<i2").tobytes(),     # (768, H) row-major: f*H + j
        ftb.astype("<i2").tobytes(),
        ow.astype("<i2").tobytes(),
        struct.pack("<i", ob),
    ])
    assert len(blob) == 4 + 4 + 2 * (768 * H + H + 2 * H) + 4
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(blob)
    os.replace(tmp, path)
    return len(blob)


# --- pure-python (stdlib) reference of the engine formula -------------------
def load_znn1_stdlib(path):
    from array import array
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:4] != MAGIC:
        raise ValueError("bad magic")
    H = struct.unpack_from("<i", blob, 4)[0]
    expect = 8 + 2 * (768 * H + 3 * H) + 4
    if len(blob) != expect:
        raise ValueError("bad length %d != %d" % (len(blob), expect))
    a = array("h")
    a.frombytes(blob[8:8 + 2 * (768 * H + 3 * H)])
    if sys.byteorder != "little":
        a.byteswap()
    a = a.tolist()
    ftw = [a[f * H:(f + 1) * H] for f in range(768)]
    off = 768 * H
    ftb = a[off:off + H]
    ow = a[off + H:off + 3 * H]
    ob = struct.unpack_from("<i", blob, len(blob) - 4)[0]
    return H, ftw, ftb, ow, ob


def engine_eval_fen(net, fen):
    """Independent stdlib re-implementation of the engine NNUE eval."""
    H, ftw, ftb, ow, ob = net
    board, side = fen.split()[:2]
    accw = list(ftb)
    accb = list(ftb)
    rank, f = 7, 0
    for ch in board:
        if ch == "/":
            rank -= 1
            f = 0
            continue
        if ch.isdigit():
            f += int(ch)
            continue
        white = ch.isupper()
        pt = "pnbrqk".index(ch.lower())
        sq = rank * 8 + f
        fw = ((0 if white else 1) * 6 + pt) * 64 + sq
        fb = ((0 if not white else 1) * 6 + pt) * 64 + (sq ^ 56)
        rw, rb = ftw[fw], ftw[fb]
        for j in range(H):
            accw[j] += rw[j]
            accb[j] += rb[j]
        f += 1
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
    return num // den if num >= 0 else -((-num) // den)   # truncate toward zero


def self_check(model, path, data, n=200):
    net = load_znn1_stdlib(path)
    fens = list(data["val_fens"][:n])
    rows = data["val_fen_rows"][:n]
    if not fens:
        print("self-check: no validation FENs available; skipped")
        return None
    with torch.no_grad():
        idx = torch.from_numpy(data["idx"][rows].astype(np.int64))
        stm = torch.from_numpy(data["stm"][rows].astype(np.float32))
        fcp = (model(idx, stm) * SCALE).numpy()
    diffs = []
    for fen, fc in zip(fens, fcp):
        ic = engine_eval_fen(net, fen)
        diffs.append(abs(ic - float(fc)))
    # symmetry check: colour-flipped position must give the same stm eval
    asym = 0
    for fen in fens[:50]:
        asym = max(asym, abs(engine_eval_fen(net, fen) - engine_eval_fen(net, mirror_fen(fen))))
    mx, mean = max(diffs), sum(diffs) / len(diffs)
    print("self-check (%d val positions): float-vs-int cp max |diff| %.2f, mean %.2f; "
          "mirror asymmetry max %d cp" % (len(diffs), mx, mean, asym))
    return mx, mean, asym


def mirror_fen(fen):
    """Colour-flip a FEN (swap colours, mirror ranks, flip side to move)."""
    sp = fen.split()
    board = "/".join(r.swapcase() for r in reversed(sp[0].split("/")))
    side = "b" if sp[1] == "w" else "w"
    return board + " " + side + " - - 0 1"


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def evaluate(model, tensors, rows, args):
    idx_all, stm_all, score_all, res_all = tensors
    model.eval()
    tot, n = 0.0, 0
    preds, scs = [], []
    with torch.no_grad():
        for s in range(0, len(rows), args.batch_size):
            r = rows[s:s + args.batch_size]
            idx = idx_all[r].long()
            stm = stm_all[r]
            sc = score_all[r]
            out = model(idx, stm)
            t = targets(sc, res_all[r], stm, args.wdl, args.scale)
            p = torch.sigmoid(out * SCALE / (args.scale * args.cp_scale))
            tot += float(((p - t).abs() ** args.power).sum())
            n += len(r)
            preds.append(out * SCALE / args.cp_scale)  # back on the label scale
            scs.append(sc)
    model.train()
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


def main():
    ap = argparse.ArgumentParser(description="Train the Zimua NNUE")
    ap.add_argument("--data", nargs="+", default=["data/gen1"],
                    help="data dir(s) and/or glob(s); all *.txt are read")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.05,
                    help="cosine schedule floor as a fraction of --lr")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--no-qat", action="store_true",
                    help="train the output layer in plain float (default: "
                         "fake-quantize it to the 1/QB grid, see ZimuaNet)")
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

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_dataset(args)
    N = len(data["stm"])
    val_mask = data["val"]
    train_rows = np.nonzero(~val_mask)[0]
    val_rows = np.nonzero(val_mask)[0]
    print("train %d  val %d" % (len(train_rows), len(val_rows)), flush=True)
    if len(train_rows) == 0:
        sys.exit("no training positions")

    tensors = (
        torch.from_numpy(data["idx"]),                         # int16, converted per batch
        torch.from_numpy(data["stm"].astype(np.float32)),
        torch.from_numpy(data["score"].astype(np.float32)),
        torch.from_numpy(data["result"].astype(np.float32)),
    )
    idx_all, stm_all, score_all, res_all = tensors

    model = ZimuaNet(args.hidden)
    model.fake_quant = not args.no_qat
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        if ck.get("hidden") != args.hidden:
            sys.exit("checkpoint hidden=%s != --hidden %d" % (ck.get("hidden"), args.hidden))
        model.load_state_dict(ck["model"])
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
            out = model(idx, stm)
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
            torch.save({"model": model.state_dict(), "hidden": args.hidden, "epoch": ep,
                        "args": vars(args)}, args.checkpoint)

    model.eval()
    size = export_znn1(model, args.out)
    print("exported %s (%d bytes, H=%d)" % (args.out, size, args.hidden))
    res = self_check(model, args.out, data, args.check_positions)
    if res is not None:
        mx, mean, asym = res
        if mx > 25 or mean > 5 or asym != 0:
            print("FAILED: self-check exceeded tolerance (max diff > 25cp, mean > 5cp, or asymmetric)")
            sys.exit(2)
        print("self-check OK")


if __name__ == "__main__":
    main()
