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
data for another **+62 Elo** over v1.8 (600 games, CI +37..+88), and
v1.10, trained on a second generation of positions from v1.9's own
games, **+115 Elo** over v1.9 (600 games, CI +89..+141). See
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

- NNUE (default since v1.8): the shipped net `nnue/zimua.nnue` (v1.10) has
  H=64 and 8 output buckets, trained on two generations of
  Stockfish-labelled positions from Zimua's own self-play games (gen1
  from hand-crafted-eval play, gen2 from the v1.9 net). A small quantized network (768 inputs per perspective → shared
  feature transformer of width H → CReLU → 1 output, side-to-move
  relative), loaded from `nnue/zimua.nnue` with the standard library only
  (`struct`/`array`, "ZNN1" format, "ZNN2" with B material-indexed
  output buckets: bucket = (pieces on board - 2) // 4, or "ZNN3", which
  adds HalfKA-style king buckets with left-right mirroring, see
  `nnue/README.md`). Two accumulators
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
  add any third-party UCI engine by its command. An optional `"options"`
  object sets UCI options after the handshake, e.g. a strength-limited
  Stockfish as a rating yardstick:
  `{"name": "Stockfish 2000", "cmd": "/usr/bin/stockfish", "options":
  {"UCI_LimitStrength": true, "UCI_Elo": 2000}}`. Option names are checked
  against what the engine advertises (a typo stops the tournament instead
  of silently playing at full strength). Use `--engines FILE` to keep such
  lists separate from the default `engines.json`.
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

## Game analysis (analyze_games.py)

Elo says *how much* stronger a version is; `analyze_games.py` says *where*
Zimua loses points and *why*, so the next change can target the right
thing (network/data, search/pruning, or time management). It replays the
games with Stockfish and scores every Zimua move:

```sh
.venv/bin/python analyze_games.py tournaments/night1/all.pgn \
    --report night1.md --csv night1-moves.csv --epd night1-worst.epd
.venv/bin/python analyze_games.py matches/34-v17-capstone.pgn --depth 12
.venv/bin/python analyze_games.py tournaments/night1/games/ \
    --players 'Zimua 1\.8' --stockfish /usr/bin/stockfish --nodes 200000
```

It reads tournament PGNs (with their `{+0.32/14 1.25s}` comments and
`book` mark), match.py PGNs (bare moves; the opening-book prefix is
recognised from match.py's `OPENINGS` as the longest line both games of
a Round 2k−1/2k pair start with, or pass `--skip-plies N`) and GUI PGNs. `--players REGEX` picks whose moves are judged (default: names
containing "Zimua"). Each unique position is searched once by
single-threaded Stockfish (`--depth 14` by default, `--workers` = CPU
count) and cached in `analysis-cache.sqlite` next to the first input
(`--cache`; `analysis-cache.sqlite*` is git-ignored), so re-runs skip
Stockfish entirely (only the games are replayed: seconds for a few hundred
games, ~40 s for 1200 games) and Ctrl+C or a crashed Stockfish loses
nothing; just rerun to resume. A run with missing positions says
**Partial results** in the report. About 30–35 positions/s at depth 14 on 4 cores.

The report (`--report`, markdown; a summary table goes to stdout) shows per
player: accuracy and ACPL, the best-move rate, inaccuracies / mistakes /
blunders per 100 moves, broken down **by phase** (opening = first 20 plies
after book, endgame = ≤ 12 men or queenless ≤ 14) and **by NNUE output
bucket** ((men − 2) // 4); then a cross-player comparison and the worst N
moves with FEN, Stockfish's move and the cause. `--csv` has one row per
move for your own slicing; `--epd` writes the worst positions with `bm`
(Stockfish's move) — usable as a test suite or as extra training
positions.

A move's **loss** is the drop in win probability (lichess curve, from the
mover's side) between Stockfish's best move and the move played;
inaccuracy / mistake / blunder start at 5 / 10 / 15 points (lichess'
thresholds; `--thresholds` to change). How to read the **causes** of
mistakes and blunders:

- **positional** — no material changes hands in Stockfish's line: Zimua
  simply evaluated the position wrongly → network / training data. Check
  which phase and NNUE bucket they cluster in.
- **tactical** — Stockfish's best line ends ≥ 2 points of material (or a
  mate) ahead of its line after the played move (8–12 plies; PVs that
  Stockfish cut short are continued from their end position): *drops
  material* if the played line also ends ≥ 2 below the material before
  the move, else *misses material*; *allows mate* / *misses mate*.
  Material that is lost whatever the mover does does not count. The
  detection depth is the deeper of: where Stockfish sees the refutation
  of the played move, and where it finds the better move.
  - *within own depth*: Stockfish sees it at a depth no deeper than
    Zimua's own search reached → Zimua had the depth but pruned or
    reduced the critical line, or its quiescence/leaf eval failed → search
    and pruning.
  - *beyond horizon*: Stockfish needs more depth than Zimua searched →
    speed / depth (or accept it).
- **misjudged** — Zimua's own score for its move was > 1.5 pawns more
  optimistic than Stockfish's (needs score comments). Zimua's scores are
  first divided by `--engine-scale` (default 0.75, the scale its nets are
  trained to and its hand-crafted eval roughly matches), so both are
  compared on Stockfish's scale; `--engine-scale 1` compares raw.
- **short think** — the move used < 1/3 of Zimua's median think time in
  that game; mistakes concentrating here point at time management.

Causes that need the engine's own score, depth or time are only reported
for PGNs with move comments (tournament.py, cutechess, BanksiaGUI);
match.py PGNs give the Stockfish-side analysis only.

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
