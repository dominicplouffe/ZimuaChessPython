# Zimua Chess Engine

A complete UCI chess engine written in pure Python. The engine itself has
**no dependencies**; the testing/match/tournament tooling needs
`pip install -r requirements.txt` (python-chess, used as referee), and
training the neural-network evaluation also needs
`requirements-nnue.txt` (numpy, PyTorch).

Since v1.8 Zimua evaluates positions with a small neural network (NNUE)
that it learned from data instead of hand-written tables. v1.8 measured
**+28 Elo** over v1.7 in 600 games at 100 ms/move (CI +2..+55) and about
**+190 Elo** over the strongest hand-crafted versions in a 60+1
round-robin; v1.9 adds material-indexed output buckets and more training
data for another **+62 Elo** over v1.8 (600 games, CI +37..+88). See
[Neural-network evaluation](#neural-network-evaluation-nnue) below.

See [ROADMAP.md](ROADMAP.md) for the current-state assessment and the
prioritized improvement backlog.

## Features

**Full rules of chess**

- Castling (with all attack/occupancy legality conditions)
- En passant (including the discovered-check pin edge case)
- Promotion (queen, rook, bishop, knight)
- Fifty-move rule, threefold repetition, stalemate, checkmate
- Insufficient-material draws (K vs K, KN vs K, KB vs K)

**Search**

- Iterative deepening negamax with alpha-beta pruning
- Principal variation search (PVS)
- Quiescence search with delta pruning
- Transposition table (Zobrist hashing)
- Null-move pruning, late move reductions, check extensions
- Move ordering: TT move, MVV-LVA captures, killers, history heuristic
- Mate-distance pruning; correct mate-in-N scores

**Evaluation**

- NNUE (default since v1.8): the shipped net `nnue/zimua.nnue` (v1.9) has
  H=64 and 8 output buckets, trained on ~3.1M Stockfish-labelled positions
  from Zimua's own self-play games. A small quantized network (768 inputs per perspective → shared
  feature transformer of width H → CReLU → 1 output, side-to-move
  relative), loaded from `nnue/zimua.nnue` with the standard library only
  (`struct`/`array`, "ZNN1" format, or "ZNN2" with B material-indexed
  output buckets: bucket = (pieces on board - 2) // 4). Two accumulators
  per position are updated incrementally in make/unmake; trained with
  `nnue/train.py` on self-play data from `nnue/datagen.py`
- Fallback hand-crafted eval (used when no net is found or `UseNNUE` is
  off): tapered midgame/endgame PeSTO piece-square tables plus passed-pawn
  bonuses, updated incrementally in make/unmake
- UCI options `EvalFile` (default `zimua.nnue`) and `UseNNUE` (default
  true). A relative `EvalFile` is looked up (1) next to the running script,
  (2) in its `nnue/` folder, (3) in the working directory. The engine
  reports the eval in use with `info string eval: ...` on `uci` and on the
  `isready` after changing either option; the debug `eval` command prints
  both the NNUE and the HCE score
- `snapshot.py X` copies the current net to `versions/zimua-X.nnue` and
  points the frozen engine's `DEFAULT_EVALFILE` at it, so snapshots stay
  self-contained

**Protocol**

- UCI: `uci`, `isready`, `setoption`, `ucinewgame`, `position`,
  `go` (`movetime`, `wtime`/`btime`/`winc`/`binc`/`movestogo`,
  `depth`, `nodes`, `infinite`), `stop`, `quit`
- Search runs on a background thread so `stop` works instantly

## Usage

```sh
python main.py
```

That starts the UCI loop. Point any UCI GUI (CuteChess, Arena, Banksia,
lichess-bot, ...) at `main.py` with Python as the interpreter — or better,
at the `ziuma.sh` wrapper, which runs the engine under PyPy when `pypy3`
is on the `PATH` and falls back to `python3` otherwise (paths resolve
relative to the script, so it works on any machine). PyPy searches ~3×
faster, worth about two extra plies and a measured **+269 Elo** over the
same code on CPython. The gap is larger with the NNUE eval, whose cost
grows with the net's hidden size H. In node-limited benchmarks under
CPython the H=32 net runs at 75-90% of the hand-crafted eval's speed, but an
H=256 net runs ~7× slower than the HCE; under PyPy an H=256 net still
reaches ~75k nps. The `info string eval:` line names the
interpreter; keep shipped nets small, or use PyPy, or set `UseNNUE false`
on CPython if a large net proves too slow.

### Setting the thinking time

Two ways:

1. **Standard UCI** — per move, in milliseconds:

   ```
   go movetime 5000
   ```

2. **Engine option** — force a fixed number of seconds for *every* move,
   overriding whatever clock the GUI sends:

   ```
   setoption name ThinkTime value 5
   ```

   Set it back to `0` to return to normal clock management. Most GUIs show
   `ThinkTime` in the engine's options dialog.

When given a full clock (`go wtime ... btime ...`), the engine budgets
roughly `remaining/30 + 0.75 × increment` per move.

### Quick manual session

```
uci
isready
position startpos moves e2e4 e7e5
go movetime 3000
```

The engine prints `info depth ... score cp ... pv ...` lines while it
thinks, then `bestmove ...`.

### Debug commands (non-UCI extras)

- `d` — print the board and FEN
- `perft <n>` — count legal move paths to depth *n* (split by root move)
- `eval` — static evaluation of the current position (NNUE and HCE scores when a net is loaded)

## Neural-network evaluation (NNUE)

The full pipeline is documented in [nnue/README.md](nnue/README.md); in
short:

1. **Self-play positions:** `pypy3 nnue/datagen.py --out data/gen1` plays Zimua against
   itself from randomised openings and records quiet positions.
2. **Labels:** `nnue/label_stockfish.py` re-scores every position with
   Stockfish (depth 9 by default) — or keep Zimua's own search scores for
   a purely self-taught net.
3. **Training:** `nnue/train.py` (PyTorch, CPU is enough) trains the net
   and exports the integer `.nnue` file the engine reads with the
   standard library only. It self-checks that the engine's integer eval
   matches the float model.
4. **Testing:** copy the net to `nnue/zimua.nnue`; every match log shows
   which eval each engine used (`eval: NNUE ... (H=64)`), then gate it
   with `match.py` like any other change.

What the v1.8 work established (details in
[matches/README.md](matches/README.md)):

- **Output scale matters.** Stockfish's centipawns run larger than the
  hand-crafted eval's, and the search's margins were tuned for the
  latter: the first net lost ~180 Elo to v1.7 for that reason alone, and
  the same net scaled by 0.75 played level. Train with `--cp-scale 0.75`.
- **Size:** H=32, 64 and 128 nets all beat v1.7 and were within noise of
  each other; v1.8 ships H=64 (fastest of the strong ones).
- **Time control:** the gain is larger at longer time controls (deeper
  search makes a better eval pay off more).
- **Output buckets** (`train.py --buckets 8`, ZNN2 format): one output
  layer per material band, bucket = (pieces - 2) // 4. Together with ~70%
  more data they gave v1.9 +62 Elo over v1.8 (600 games). Frozen versions
  before 1.9 cannot read ZNN2 nets.

The frozen releases in `versions/` each carry their own copy of their
net, so retraining never changes them.

## Versions and match testing

`main.py` is always the development tip. Known-good releases are frozen as
immutable, self-contained snapshots under `versions/`:

```sh
python snapshot.py 1.1        # freezes main.py as versions/zimua-1.1.py
```

Each snapshot also gets a `versions/zimua-<ver>.sh` wrapper so it can be
registered as a separate engine in any UCI GUI (BanksiaGUI, CuteChess, ...).
Every version reports its own UCI name (`Zimua 1.0`, `Zimua 1.1-dev`), so
you can run GUI tournaments between Zimua versions — or against third-party
engines — and read the results straight from the GUI. `match.py` below is
an optional command-line alternative for the same job.

To find out whether a change to `main.py` actually made the engine stronger,
play it against a frozen baseline:

```sh
.venv/bin/python match.py                          # main.py vs newest frozen version
.venv/bin/python match.py --games 200 --movetime 100
.venv/bin/python match.py --e2 versions/zimua-1.0.py --pgn match.pgn
.venv/bin/python match.py --python1 pypy3          # candidate under PyPy
```

The runner plays color-swapped game pairs from a built-in opening book,
referees every move with python-chess (an illegal move or crash forfeits),
adjudicates lopsided and dead-drawn games early, and reports wins/losses/
draws with an Elo estimate, 95% confidence interval and likelihood of
superiority. Trust the verdict line: anything whose confidence interval
straddles zero needs more games, not enthusiasm.

Every match's PGN and outcome is archived in [matches/](matches/) —
`matches/README.md` is the ledger of every experiment, including the
failures and what was learned from them.

The development workflow for every strength-affecting change:

1. Make the change in `main.py`.
2. `python tests.py --quick` — correctness first.
3. `.venv/bin/python match.py --games 200` against the frozen baseline.
4. Keep the change only on a GAIN verdict; then `python snapshot.py <ver>`
   to make it the new baseline.

## Tournaments (with live web viewer)

Run a full round-robin between engine versions (or any UCI engines):

```sh
./tournament.sh night1 --iterations 10 --base-time 10 --increment 0.1
```

Then open **http://127.0.0.1:8080** — a broadcast-style viewer
(`web/tournament.html`):

- **Live board** with animated pieces, last-move and check highlights, an
  evaluation bar, and arrows for the moving engine's current best move
  (solid) and what its opponent expected (dashed).
- **Player cards** with running clocks (red under 10 s), tournament rank,
  score and Elo, and captured material.
- **Engine panels** streaming each engine's search as it thinks: eval,
  depth/seldepth, nodes, speed, time and the principal variation in SAN.
- **Evaluation / time / depth charts**: hover for details, click to jump to
  that move.
- **Move list** in figurine SAN with per-move eval and time; book moves are
  marked, and big eval swings get `?` / `??`.
- **Standings** with Elo ± 95% error, W/D/L bars, score as White/Black and
  recent form; a heat-mapped **crosstable**; a filterable **games** list;
  **statistics** (results by colour, how games ended, openings, records);
  the upcoming **schedule**; and a champion podium when the event finishes.
- **Replay** any finished game (`/#/game/<n>`) with reconstructed clocks
  and each engine's PV per move, plus PGN download. The PGNs carry
  cutechess-style `{+0.32/14 1.25s}` move comments.
- Keyboard: `←/→` step, `↑/↓` first/last, `Space` auto-play, `F` flip,
  `L` back to live, `?` help. Board themes, arrows, sounds, figurines and
  coordinates can be changed in settings (⚙).

- Engines come from `engines.json` (`[{"name": ..., "cmd": ...}, ...]`) —
  add any third-party UCI engine by its command.
- `--iterations N` = N color-swapped pairs per opponent (10 → 20 games
  against each engine).
- Real clock time control: `--base-time` seconds + `--increment` seconds
  per move, optional `--move-cap` hard per-move limit (enforced via UCI
  `stop`); flag falls forfeit.
- Game play order is randomized per tournament (so no engine's games are
  front-loaded). The chosen seed is saved and reused on resume; pass
  `--order-seed N` to reproduce a specific order.
- Games may be adjudicated early: a win when both engines agree one side
  is ≥ +7 pawns for 4 plies, a dead draw when both agree it is ≈ level
  (±0.15) for 8 plies after move 50, and a draw at the `--max-plies` cap
  (default 350). Pass `--no-adjudication` to disable all of that and play
  every game to a natural finish (checkmate, stalemate, draw by rule,
  flag fall, illegal move, or crash).
- Runs detached in the background; stop with
  `kill $(cat tournaments/<name>/pid)`. Rerunning the same name resumes
  (re-pass the same flags, including `--no-adjudication` if used).
- Web UI binds to localhost by default; pass `--host <your LAN IP>` (e.g.
  `--host 192.168.0.19`) or `--host 0.0.0.0` to watch from other devices
  on your network. There is no authentication — only use it on networks
  you trust.
- Results persist in `tournaments/<name>/` (state.json, per-game PGNs,
  combined all.pgn).
- Games run strictly one at a time — this machine's asymmetric cores make
  concurrent games unfair (see matches/README.md).

Rough duration math: 6 engines × 10 iterations = 300 games; at 10+0.1
that's ~3–5 hours. 50 iterations at 60+0.6 is multi-day.

## Tests

```sh
python tests.py           # full suite (~2-3 min)
python tests.py --quick   # skips the deepest perft counts (~20 s)
```

The suite verifies:

- **Perft** node counts against published reference values for the standard
  test positions (start position, Kiwipete, CPW positions 3-6, en-passant
  pin edge cases)
- Incremental hash/eval/phase consistency across an entire search tree
- Mate finding, stalemate/checkmate detection, draw rules
- Full-game cross-validation of every legal move against `python-chess`
  (skipped automatically if the package isn't installed)
- The UCI protocol end-to-end via a subprocess, including time controls,
  `ThinkTime`, and `stop` during `go infinite`
