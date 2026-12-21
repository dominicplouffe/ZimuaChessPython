# Zimua NNUE pipeline

Zimua can use a small NNUE-style network (efficiently updatable neural
network) instead of the hand-crafted eval (PeSTO PSTs + passed pawns) during
search. The engine (`main.py`) reads the net with the standard library only.
Training uses PyTorch and numpy (plus python-chess for Stockfish labelling).
Install them into the project venv:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-nnue.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

Data generation needs PyPy (`pypy3`) for speed; it needs no packages.

```
nnue/datagen.py  --self-play-->  data/<gen>/*.txt  --nnue/train.py-->  nnue/zimua.nnue  -->  main.py
```

## 1. Data generation

`nnue/datagen.py` plays self-play games and writes one position per line:

```
<fen>;<score>;<result>
```

* `score`: search score in centipawns from the **side to move**'s point of view (int)
* `result`: game result from **White**'s point of view: `1`, `0.5` or `0`

Output goes to `data/gen1/*.txt`, one file per worker. `data/` is gitignored.

```sh
pypy3 nnue/datagen.py --out data/gen1 --workers 16 --nodes 5000 --hours 6
```

Self-play uses the hand-crafted eval by default (`--eval hce`). Pass
`--eval path/to/net.nnue` to self-play with a network instead (for a second
generation trained on the first net's games). Note that `main.py` auto-loads
`nnue/zimua.nnue` on import; datagen overrides that with `--eval`.

### 1b. Optional: relabel with Stockfish

`nnue/label_stockfish.py` replaces each position's Zimua score with a
Stockfish evaluation (same line format, game result kept). Stockfish labels
are far more accurate and fast to produce, so self-play then only has to
supply realistic positions and can run at fewer nodes:

```sh
pypy3 nnue/datagen.py --out data/gen1 --workers 16 --nodes 2000 --hours 6
.venv/bin/python nnue/label_stockfish.py --input data/gen1 \
    --out data/gen1-sf.txt --stockfish /usr/games/stockfish --depth 9 --workers 16
.venv/bin/python nnue/train.py --data data/gen1-sf.txt
```

About half the positions are dropped (Stockfish's best move is a capture or
promotion, or it sees a mate), so generate roughly twice what you want to
keep. Use `train.py --wdl 0` to train on the Stockfish score alone. One
single-threaded Stockfish 16 labels about 90 positions/s at depth 9.

### 1c. Optional: aim the data at a phase, from real games

Self-play from random openings covers what the net plays against itself. To
add positions like the ones Zimua actually meets (for example on Lichess) in
the phase where it errs, take them from PGN games with
`nnue/pgn_positions.py`. It writes the real positions (in this format, with the
game's real result and a placeholder score of 0) and a list of start
positions. Then label the real positions and play self-play games from the
start positions, recording only a range of piece counts:

```sh
curl -s 'https://lichess.org/api/games/user/Zimua' > data/zimua.pgn
.venv/bin/python nnue/pgn_positions.py data/zimua.pgn --min-men 15 \
    --max-men 28 --out data/lz/real.txt --starts data/lz/starts.txt \
    --starts-min-men 18 --starts-max-men 30
.venv/bin/python nnue/label_stockfish.py --input data/lz/real.txt \
    --out data/lz-real-sf.txt --stockfish /usr/games/stockfish --depth 12
pypy3 nnue/datagen.py --out data/lz/selfplay --workers 4 --nodes 1500 \
    --nodes-jitter 0.25 --eval nnue/zimua.nnue \
    --start-fens data/lz/starts.txt --min-men 15 --max-men 28
.venv/bin/python nnue/label_stockfish.py --input data/lz/selfplay \
    --out data/lz-selfplay-sf.txt --stockfish /usr/games/stockfish --depth 12
```

`--start-fens` gives each worker its share of the file's lines, one game
from each line in random order, and the worker stops when its share runs out.
`--min-men`/`--max-men` count all pieces, kings included. Positions outside
the window are played but not recorded. `--nodes-jitter F` varies the node
limit per game by ±F, so games from similar start positions differ.

## 2. Training

```
.venv/bin/python nnue/train.py --data data/gen1 --hidden 64 --epochs 30 \
    --checkpoint nnue/zimua.pt --out nnue/zimua.nnue
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--data D [D ...]` | `data/gen1` | Directories, globs, or both. Every `*.txt` is read. |
| `--hidden H` | 64 | Feature-transformer width |
| `--buckets B` | 1 | Output buckets, chosen by piece count (see below). `1` = single output, exported as ZNN1; `B > 1` exports ZNN2 (8 is the useful maximum: legal positions never reach bucket 8). Range 1..64 |
| `--king-buckets N` | 1 | King-bucketed inputs (HalfKA-style, see below). `N` is one of 1, 4, 8, 16, 32; `N > 1` also mirrors the board left-right when the perspective's king is on files e-h, and exports ZNN3. `1` = plain 768 inputs (ZNN1/ZNN2 files, same formats as before) |
| `--init-from PATH` | none | Warm start from a ZNN1/ZNN2/ZNN3 net or a `.pt` checkpoint (see below). Not combinable with `--resume` |
| `--epochs` | 20 | Number of training epochs. `0` with `--resume` just re-exports the net. |
| `--batch-size` | 16384 | Batch size |
| `--lr` / `--lr-min-frac` | 1e-3 / 0.05 | AdamW learning rate. A per-step cosine schedule lowers it to `lr*lr_min_frac`. |
| `--weight-decay` | 0 | AdamW weight decay |
| `--wdl` | 0.3 | Lambda, the weight of the game result in the target |
| `--scale K` | 400 | K in `sigmoid(cp/K)` |
| `--power` | 2.0 | Loss exponent: 2 is MSE, 2.5 is the usual NNUE variant |
| `--val-frac` | 0.02 | Validation fraction. The split uses `crc32(fen)`, so it stays the same across runs. |
| `--dedup` | off | Merge identical positions (FEN minus move counters), averaging their score and result |
| `--max-positions` | all | Limit on positions read |
| `--threads` | 1 | Passed to `torch.set_num_threads` |
| `--seed` | 1 | RNG seed |
| `--checkpoint` | none | Saves float weights (`.pt`) after every epoch |
| `--resume` | none | Starts from a `.pt` checkpoint (same `--hidden` and `--king-buckets`) |
| `--out` | `nnue/zimua.nnue` | Quantized net: ZNN3 with `--king-buckets > 1`, else ZNN1 for `--buckets 1` and ZNN2 otherwise |
| `--cache-dir` / `--no-cache` | `<first data dir>/cache` | Location of the preprocessed `.npz` cache |
| `--check-positions` | 200 | Number of positions in the export self-check |
| `--no-qat` | off | Train the output layer and FT in plain float instead of fake-quantized (see below) |

The loss is `|sigmoid(out*400/K) - target|^power`, where
`target = wdl*result_stm + (1-wdl)*sigmoid(score/K)` and `result_stm` is the
result from the side to move's point of view.

**Output buckets (`--buckets`):** the output layer has B separate
`2H -> 1` weight sets. Each position uses the one for its material:
`n` = number of pieces on the board including both kings (2..32),
`bucket = min((n - 2) // 4, B - 1)`. With B = 8, bucket 0 is 2-5 pieces and
bucket 7 is 30-32. The feature transformer and CReLU are shared by all
buckets. Captures (including en passant) lower `n` by one; promotions do not
change it. A colour-flipped position has the same `n`, so mirror symmetry
still holds exactly. All buckets start with identical weights, so a fresh
B = 8 net computes the same function as a fresh B = 1 net, and the buckets
diverge during training. After training, the trainer prints the number of
validation positions and the validation loss for each bucket, so you can see
whether the endgame buckets are starved of data.

The default is `--buckets 1`, so existing commands keep writing ZNN1 files.
Pass `--buckets 8` to train a bucketed net. ZNN2 files load only in engines
that know the format: the frozen engines in `versions/` reject them
("bad magic") and fall back to the hand-crafted eval.

`--resume` accepts checkpoints written before buckets existed (single
output layer). With `--buckets 1` they load as before. With `--buckets B > 1`
the single output layer is copied into every bucket. A checkpoint with
B > 1 buckets can only be resumed with the same `--buckets`.

**King buckets (`--king-buckets`):** with `N > 1` the feature transformer
has `N` blocks of 768 rows, one per *king bucket*. Each perspective picks a
block by the square of its **own** king (in its relative coordinates: `sq64`
for White, `sq64 ^ 56` for Black). If that king is on files e-h the
perspective also sees the board mirrored left-right (every square `^ 7`), so
only files a-d need buckets. The predefined layouts (squares after
mirroring, rank 1 = the perspective's back rank):

| N | Layout |
|---|--------|
| 1 | one bucket, no mirroring (today's 768-input net) |
| 4 | rank 1 a-b → 0, rank 1 c-d → 1, rank 2 → 2, ranks 3-8 → 3 |
| 8 | rank 1: a → 0, b → 1, c → 2, d → 3; rank 2: a-b → 4, c-d → 5; ranks 3-4 → 6; ranks 5-8 → 7 |
| 16 | ranks 1-2: each square its own bucket (0..7, `rank*4 + file`); rank 3: a-b → 8, c-d → 9; rank 4: a-b → 10, c-d → 11; ranks 5-6: a-b → 12, c-d → 13; ranks 7-8: a-b → 14, c-d → 15 |
| 32 | every square of files a-d its own bucket (`rank*4 + file`) |

The stored 64-entry table also fills files e-h with the value of the
mirrored square (`table[sq] == table[sq ^ 7]`). The FT bias, CReLU, output
buckets and quantization are unchanged, so the net costs the engine the same
per eval; only a king move that changes the bucket or crosses the d/e file
forces that perspective's accumulator to be rebuilt.

*Data needs:* every king bucket has its own 768 x H weights, and each one
is trained only by the positions whose king sits in it. Most positions have
the king on the back rank (castled), so the later buckets get little data.
Each bucket multiplies the FT size (KB = 8, H = 64: about 0.8 MB). For a few
million positions use 4 or 8; 16 and 32 need tens of millions. After
training, the trainer prints a compact table with the number of validation
positions and the loss per king bucket (side to move's king), and notes the
buckets with fewer than 20 validation positions.

ZNN3 files load only in engines that know the format: the frozen engines in
`versions/` (all written before king buckets) reject them ("bad magic") and
fall back to the hand-crafted eval.

**Warm start (`--init-from PATH`):** starts training from an existing net
instead of random weights. `PATH` is a ZNN1/ZNN2/ZNN3 file (dequantized:
`ft/255`, `out_w/64`, `out_b/(255*64)`) or a `.pt` checkpoint of this
trainer. Its `--hidden` must match. A 768-input source (ZNN1/ZNN2, or a
KB = 1 checkpoint) has its FT copied into **every** king bucket; a
king-bucketed source must have exactly the target's layout. A single output
layer is copied into every output bucket; otherwise the source's B must
equal `--buckets`. With mirroring (`--king-buckets` > 1) the copied rows are
permuted by `^7` (file-mirrored), so a perspective whose king is on files
e-h (about 80% of perspectives in real games) reproduces the source net
exactly (up to quantization); only perspectives with the king on a-d read
the source's weights for the mirrored squares, so the warm-started net is
an *approximation* of the source net there. The trainer
prints the source net's own validation loss (`source net:`) before
`epoch 0`, so you can see how much the warm start loses (measured on a
20k-position sample with `--king-buckets 8 --cp-scale 0.75 --wdl 0.1`: v1.9's
net 0.0075 vs 0.0092 at epoch 0; it is below the source by epoch 1). With `--king-buckets 1` and the source's B, `--init-from`
with `--epochs 0` re-exports the source net byte for byte.

```sh
.venv/bin/python nnue/train.py --data data/gen2 --hidden 64 --buckets 8 \
    --king-buckets 8 --init-from versions/zimua-1.9.nnue --epochs 20 \
    --checkpoint nnue/zimua.pt --out nnue/zimua.nnue
```

**Preprocessing:** a built-in FEN parser converts each position to
white-perspective base feature indices `(c*6+pt)*64 + sq64`: int16, fixed
width 32, padded with 768. The cache also stores both king squares (int8)
per position; positions without exactly one king per side are skipped. The
black perspective, the mirroring and the king-bucket offsets are computed
on the fly per batch, so the cache does not depend on `--king-buckets` and
memory stays at about 80 bytes per position. The cache also stores
each position's raw bucket `max(0, (n-2)//4)`, clamped to `B - 1` at load
time, so one cache serves every `--buckets`. (Caches written before king
buckets have an older version and are re-parsed once; delete the old
`train-*.npz` files by hand.) The parsed data is
cached in an `.npz` file whose name is a hash of the data files' paths, sizes
and mtimes, plus `--dedup`, `--max-positions` and `--val-frac`. While datagen
is still appending to the files, every run therefore parses them again; the
new cache replaces older caches of the same file set, so they do not pile up.
The parser skips malformed or partial lines. The train/val split and
`--dedup` key on the position (board, side to move, castling, en passant),
ignoring the halfmove/fullmove counters.

**Reported metrics:** the trainer prints the validation loss after every
epoch. It also prints these statistics, which compare predicted cp with the
search score:

* sign agreement
* Pearson correlation
* mean absolute error, with each error capped at 2000 cp

**Quantization-aware training:** by default the forward pass rounds
`out_weight` to the engine's 1/QB grid (QB = 64) and the FT weights and bias
to the 1/QA grid (QA = 255), with straight-through gradients. Trained output
weights are small (about 0.2, i.e. only ~15 grid steps), so rounding them
only at export time biased a real net by ~10 cp on average (self-check mean
11 cp, failing). The FT rounding matters once the output weights grow (about
0.3 in a warm-started or well-trained net): each accumulator sums ~32 rounding
errors, which cost ~4-5 cp mean and 20-40 cp max (a fine-tune of a real H=32
net failed the self-check). With both fake-quantized the float model computes
the exported integer net exactly, up to the engine's truncation (self-check
max ~1 cp). `--no-qat` restores plain float training for both (earlier versions of the
trainer fake-quantized only the output layer).

**Export and self-check:** after training, the trainer writes the ZNN1 file
(`--buckets 1`, byte-identical to the pre-bucket format), the ZNN2 file
(`--buckets B > 1`) or the ZNN3 file (`--king-buckets N > 1`).
It then loads that file with a pure-stdlib loader and evaluates validation
FENs with an independent integer reimplementation of the engine formula
(`engine_eval_fen`). It checks two things:

* The integer eval is compared with the float model's eval. The check fails
  (exit code 2) if the maximum difference exceeds 25 cp or the mean exceeds
  5 cp.
* Each position is compared with its colour-flipped mirror. The two evals
  must be exactly equal.

With B > 1, up to 10 extra validation positions per bucket are added to the
check, so every bucket that has validation data is tested. With king
buckets, up to 10 more are added for each of the four combinations of the
white and black king's half of the board (files a-d / e-h) and for each
side-to-move king bucket, so both mirrored and unmirrored perspectives are
checked.

### Output scale (`--cp-scale`)

Zimua's search margins (aspiration window, quiescence delta pruning, ...)
were tuned for the hand-crafted eval. Stockfish-labelled nets learn
Stockfish's larger centipawn scale, and an unscaled gen1 net lost about
180 Elo to v1.7 for that reason alone; the same net with its output
multiplied by 0.75 played level. `--cp-scale F` trains the net to output
`F x` the label score (the loss is adjusted, so learning is unaffected).
Match-test the factor; see matches/README.md for the measurements.

## 3. Where the net goes

The default location is `nnue/zimua.nnue`. Final nets are committed to the
repository. Keep `.pt` checkpoints out of the repo, or store them alongside
the net if you need them.

## 4. Testing a net

1. Run `train.py`. Its self-check confirms that the float model and the
   integer eval agree.
2. Start the engine and run the UCI `eval` debug command on a few positions,
   then compare the output with `engine_eval_fen` in `train.py`. The results
   must match exactly.
3. Play a match against the previous version with the procedure in
   `ROADMAP.md` (Testing methodology). Keep the net only if it wins.

---

## Contract (trainer and engine must follow this exactly)

* **Squares:** `sq64 = rank*8 + file`, so a1=0, h1=7, a8=56. `main.py` uses
  0x88 internally and converts with its `SQ64` table.
* **Piece types:** pawn=0, knight=1, bishop=2, rook=3, queen=4, king=5.
  `main.py`'s `ptype` runs from 1 to 6, so subtract 1.
* **Inputs:** two perspectives, each a `KB*768`-feature binary input
  (KB = 1 for ZNN1/ZNN2).
  * WHITE perspective base index = `(rel_color*6 + pt)*64 + sq_rel`, `sq_rel = sq64`, where `rel_color = 0` if the piece is white, else 1.
  * BLACK perspective base index = `(rel_color*6 + pt)*64 + sq_rel`, `sq_rel = sq64 ^ 56`, where `rel_color = 0` if the piece is black, else 1.
  * King bucket of perspective p (ZNN3): `ksq` = p's own king square in p's relative coordinates (`sq64` for White, `sq64 ^ 56` for Black); `m = mirror and (ksq & 7) >= 4`; `x = 7 if m else 0`; `kb = king_bucket_table[ksq ^ x]`.
  * Feature index = `kb*768 + (rel_color*6 + pt)*64 + (sq_rel ^ x)`. With KB = 1, mirror = 0 and an all-zero table this is the ZNN1/ZNN2 index.
* **Network:** one shared feature transformer, `FT: KB*768 -> H`, with the
  same weights and bias for both perspectives.
  * `acc_white = ft_bias + sum of ft_weight rows for the active white-perspective features`. `acc_black` is computed the same way.
  * `(us, them) = (acc_white, acc_black)` if White is to move, else `(acc_black, acc_white)`.
  * `hidden = concat(CReLU(us), CReLU(them))`, where `CReLU(x) = clamp(x, 0, 1)`.
  * `out = dot(out_weight[b][0:2H], hidden) + out_bias[b]`, so `eval_cp = out * 400`, from the side to move's perspective. `b` is the output bucket: `n` = number of pieces including both kings, `b = min((n - 2) // 4, B - 1)` (clamped to >= 0). ZNN1 nets have B = 1, so `b = 0`.
* **Quantization:** `QA = 255`, `QB = 64`, `SCALE = 400`.
  * `ft_weight_q = round(ft_weight*QA)` and `ft_bias_q = round(ft_bias*QA)` are int16. Training clamps `|w| <= 32767/255`.
  * `out_weight_q = round(out_weight*QB)` is int16. Training clamps `|w| <= 1.98`.
  * `out_bias_q = round(out_bias*QA*QB)` is int32.
  * Engine:
    1. `acc = ft_bias_q + sum of ft_weight_q rows`
    2. `v_i = clamp(acc_i, 0, QA)`
    3. `s = sum(v_i * out_weight_q[b]_i)` over `us` then `them`, plus `out_bias_q[b]`
    4. `eval_cp = s*SCALE / (QA*QB)`, truncated toward zero (not floored), so that mirrored positions give the same eval, then clamped to +/-20000.
* **File format "ZNN1"** (little-endian):
  ```
  bytes 0-3  b"ZNN1"
  int32      H
  int16[768*H] ft_weight_q   row-major by feature: (feature f, hidden j) at f*H + j
  int16[H]     ft_bias_q
  int16[2*H]   out_weight_q  first H apply to 'us', next H to 'them'
  int32        out_bias_q
  EOF        (the engine checks the exact length: 8 + 2*(771*H) + 4 bytes)
  ```
* **File format "ZNN2"** (little-endian; output buckets, written for
  `--buckets` > 1):
  ```
  bytes 0-3  b"ZNN2"
  int32      H
  int32      B             number of output buckets, 1..64
  int16[768*H] ft_weight_q   same layout/quantization as ZNN1: (feature f, hidden j) at f*H + j; QA=255
  int16[H]     ft_bias_q
  int16[B*2*H] out_weight_q  bucket b occupies [b*2H, (b+1)*2H); within a bucket first H apply to 'us', next H to 'them'; QB=64
  int32[B]     out_bias_q    scaled by QA*QB, as in ZNN1
  EOF        (exact length checked: 12 + 2*(768*H + H + 2*H*B) + 4*B bytes)
  ```
  The eval for a bucket is the ZNN1 math with that bucket's output weights
  and bias. The engine reads ZNN1, ZNN2 and ZNN3; a ZNN1 file is treated
  as B = 1.
* **File format "ZNN3"** (little-endian, packed; king buckets, written for
  `--king-buckets` > 1):
  ```
  bytes 0-3  b"ZNN3"
  int32      H             1..4096
  int32      B             output buckets, 1..64
  int32      KB            king buckets, 1..64
  uint8      mirror        0 or 1
  uint8[64]  king_bucket_table   index = post-mirror perspective-relative king square; every entry < KB
  int16[KB*768*H] ft_weight_q   (feature f = kb*768 + base, hidden j) at f*H + j; QA=255
  int16[H]     ft_bias_q
  int16[B*2*H] out_weight_q  as ZNN2
  int32[B]     out_bias_q    as ZNN2
  EOF        (header 81 bytes; exact length checked: 81 + 2*(KB*768*H + H + 2*H*B) + 4*B bytes)
  ```
  The trainer writes ZNN3 only when KB > 1 or mirror = 1; otherwise ZNN2
  (B > 1) or ZNN1 (B = 1). Engines from before king buckets (everything in
  `versions/` up to and including v1.9) cannot read ZNN3.
* **Engine side (`main.py`).** `load_network` reads all three formats and
  raises `ValueError` (the UCI engine then falls back to the HCE) on a bad
  magic, H outside 1..4096, B or KB outside 1..64, a mirror byte other than
  0/1, any of the 64 table entries >= KB (including the unused e-h entries),
  or a file whose length is not exactly the expected one. ZNN1/ZNN2 load as
  KB = 1, mirror = 0, all-zero table, and run exactly the code path they
  ran before (same evals, same node counts). The `info string eval:` line
  shows `(H=.., B=.., KB=.., mirror)` for ZNN3 nets (`, B=..` only when
  B > 1, `, mirror` only when mirror = 1); ZNN1/ZNN2 keep the old text.

  The net precomputes one `[piece][0x88 square]` row table per perspective
  and king state (bucket, mirrored?), so the incremental update stays a
  double index. `make()` updates both accumulators incrementally; when a
  king move changes its own side's king state (new bucket, or crossing the
  d/e file with mirroring), that perspective switches row table and its
  accumulator is rebuilt from the board. The rebuild is lazy: it happens on
  the first `evaluate()`, `make()` or `make_null()` from that position, so
  king moves the search rejects as illegal or prunes unexamined (about a
  third of them) cost nothing. `unmake()` restores the accumulators from the
  undo entry and the row table from the king square, so no extra undo data
  is stored.

  Rebuilds per 1000 `make()` calls (includes legality-probe makes) in a
  fixed-depth search with a v1.9-equivalent net: startpos 22-23,
  middlegame 5-12, kiwipete 26-32, rook endgame 143-204 (KB = 4 .. 32;
  KB = 16 and 32 behave alike because both give every back-rank square its
  own bucket). Under PyPy a king-bucketed net searches about 10% slower than
  the same net without king buckets in the opening and middlegame, and
  about 20% slower in king-walk endgames.
