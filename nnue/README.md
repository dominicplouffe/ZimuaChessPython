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
| `--resume` | none | Starts from a `.pt` checkpoint |
| `--out` | `nnue/zimua.nnue` | Quantized net: ZNN1 for `--buckets 1`, ZNN2 otherwise |
| `--cache-dir` / `--no-cache` | `<first data dir>/cache` | Location of the preprocessed `.npz` cache |
| `--check-positions` | 200 | Number of positions in the export self-check |
| `--no-qat` | off | Train the output layer in plain float instead of fake-quantized (see below) |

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

**Preprocessing:** a built-in FEN parser converts each position to
white-perspective feature indices: int16, fixed width 32, padded with 768.
The black perspective is derived from these on the fly. The cache also stores
each position's raw bucket `max(0, (n-2)//4)`, clamped to `B - 1` at load
time, so one cache serves every `--buckets`. The parsed data is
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

**Quantization-aware output layer:** by default the forward pass rounds
`out_weight` to the engine's 1/QB grid (QB = 64), with a straight-through
gradient. Trained output weights are small (about 0.2, i.e. only ~15 grid
steps), so rounding them only at export time biased a real net by ~10 cp on
average (self-check mean 11 cp, failing). With fake quantization the float
model already uses the exported values and the remaining error, from the FT
rounding, is about 1 cp on average. `--no-qat` restores plain float training.

**Export and self-check:** after training, the trainer writes the ZNN1 file
(`--buckets 1`, byte-identical to the pre-bucket format) or the ZNN2 file.
It then loads that file with a pure-stdlib loader and evaluates validation
FENs with an independent integer reimplementation of the engine formula
(`engine_eval_fen`). It checks two things:

* The integer eval is compared with the float model's eval. The check fails
  (exit code 2) if the maximum difference exceeds 25 cp or the mean exceeds
  5 cp.
* Each position is compared with its colour-flipped mirror. The two evals
  must be exactly equal.

With B > 1, up to 10 extra validation positions per bucket are added to the
check, so every bucket that has validation data is tested.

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
* **Inputs:** two perspectives, each a 768-feature binary input.
  * WHITE perspective index = `(rel_color*6 + pt)*64 + sq64`, where `rel_color = 0` if the piece is white, else 1.
  * BLACK perspective index = `(rel_color*6 + pt)*64 + (sq64 ^ 56)`, where `rel_color = 0` if the piece is black, else 1.
* **Network:** one shared feature transformer, `FT: 768 -> H`, with the same
  weights and bias for both perspectives.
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
  and bias. The engine reads both formats; a ZNN1 file is treated as B = 1.
