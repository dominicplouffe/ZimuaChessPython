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
games, **+115 Elo** over v1.9 (600 games, CI +89..+141). v1.11 keeps that
net and fixes time management: it had been using under half of its
thinking time (**+236 Elo** at 100 ms/move, +45 on a 10+0.1 clock). See
[Neural-network evaluation](#neural-network-evaluation-nnue) below.

**How strong is it?** A first absolute check: Zimua 1.10 won **15 of 15
games** against Stockfish limited to `UCI_Elo 1850` (`UCI_LimitStrength`),
at 60s+0.6s per game — the time control Stockfish's `UCI_Elo` is
calibrated at.
A perfect 15-game score means Zimua is at least ~260 Elo stronger than that
opponent with 95% confidence, so it plays **above roughly 2100** on that
scale (lower bound; the true figure may be higher). Caveats: Stockfish's
`UCI_Elo` is anchored to the CCRL engine rating list, which is not the
FIDE scale for human players; a
strength-limited Stockfish plays differently from a genuine engine of that
rating; and this is a short series on the author's machine. Next:
bracket the rating with Stockfish at `UCI_Elo` 2200 and 2500 (50-100
games each), then cross-check against CCRL-rated engines.

See [ROADMAP.md](ROADMAP.md) for the current-state assessment and the
prioritized improvement backlog.

**What's in this repository**

| Tool | What it is for |
|---|---|
| `main.py` | The engine (development tip); frozen releases in `versions/` ([Versions and match testing](#versions-and-match-testing)) |
| `nnue/` | Neural-network pipeline: self-play data, Stockfish labels, training ([Neural-network evaluation](#neural-network-evaluation-nnue), `nnue/README.md`) |
| `match.py` | Two-engine matches with an Elo verdict — the gate for every change |
| `tournament.py` / `tournament.sh` | Round-robin tournaments on a real clock with a live web viewer ([Tournaments](#tournaments-with-live-web-viewer)) |
| `analyze_games.py` | Stockfish analysis of Zimua's games: error rates by phase/bucket and their causes ([Game analysis](#game-analysis-analyze_gamespy)) |
| `disagree.py` | A test set of positions from lost/drawn games where Zimua and Stockfish disagree, and a scorer for engines/nets on it ([Disagreement set](#disagreement-set-disagreepy)) |
| `puzzles.py` | Lichess puzzles as a tactics test, with an estimated puzzle rating ([Puzzles](#puzzles-puzzlespy)) |
| `lichess_bot.py` | Play on lichess.org as a BOT account, with matchmaking and an opening book ([Playing on Lichess](#playing-on-lichess-lichess_botpy)) |
| `tests.py`, `tests_lichess.py` | Correctness tests ([Tests](#tests)) |
| `matches/README.md` | The ledger of every experiment and what was learned |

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
- Optional Syzygy endgame tablebases (`SyzygyPath`; needs python-chess,
  off by default) — see [Endgame tablebases](#endgame-tablebases-syzygy-optional)
- Time management (v1.11): a fixed time per move is used in full; on a
  clock, soft/hard limits; an iteration cut off by the deadline keeps the
  best root move it completed — see [Setting the thinking time](#setting-the-thinking-time)

**Evaluation**

- NNUE (default since v1.8): the shipped net `nnue/zimua.nnue` (v1.10's,
  also used by v1.11) has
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

With a fixed time per move (`movetime`, `ThinkTime`) the engine searches
until the deadline. With a full clock (`go wtime ... btime ...`) it aims
for `remaining/movestogo + 0.75 × increment` (movestogo 30 by default,
capped at a quarter of the clock), starts no new iteration after 60% of
that target, and aborts at `min(3 × target, 0.35 × remaining)`. An
iteration cut off by the deadline is not wasted: the best root move whose
search finished in it is played. `MoveOverhead` (default 20 ms) is
reserved for communication delays.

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

## Endgame tablebases (Syzygy, optional)

Zimua can probe [Syzygy](https://syzygy-tables.info/) tablebases, which
hold the exact result of every position with few pieces. This is
**optional and off by default**: without `SyzygyPath` the engine needs
nothing beyond Python and searches exactly as before.

**1. Download the tables.** The 3-4-5-piece set is about 1 GB (WDL tables
`*.rtbw` ≈ 0.4 GB, used during the search; DTZ tables `*.rtbz` ≈ 0.6 GB,
used at the root to convert won endgames). Official mirrors:
<https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/> and
<https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/>.

```sh
mkdir -p ~/syzygy && cd ~/syzygy
base=https://tablebase.lichess.ovh/tables/standard
for d in 3-4-5-wdl 3-4-5-dtz; do
    for f in $(curl -s "$base/$d/" | grep -o 'K[A-Za-z]*\.rtb[wz]' | sort -u); do
        [ -f "$f" ] || { curl -sSf -o "$f.part" "$base/$d/$f" && mv "$f.part" "$f"; }
    done
done
ls *.rtbw | wc -l     # 145 WDL files (and 145 .rtbz)
```

(Prefer this loop to a recursive `wget -r`: wget honours the site's
robots.txt, which excludes `/tables`; the loop above downloads the listed
files one by one, each to a `.part` name renamed only when complete, so an
interrupted run can simply be restarted. A corrupt or truncated table is
reported with an `info string` and ignored rather than crashing a search.)

(6-piece tables are ~150 GB and 7-piece ~17 TB; any subset works — the
engine only probes positions whose tables are present.)

**2. Install python-chess for the interpreter that runs the engine.** The
probing code is python-chess's `chess.syzygy`, imported only when
`SyzygyPath` is set:

```sh
pypy3 -m pip install --user chess        # PyPy (what ziuma.sh prefers)
python3 -m pip install --user chess      # or CPython
```

On distributions that refuse `pip --user` for the system interpreter
(Arch: "externally-managed-environment"), use a PyPy virtualenv
(`pypy3 -m venv ~/.venvs/zimua && ~/.venvs/zimua/bin/pip install chess`
and run the engine with that venv's `pypy3`). If `chess` is not importable,
Zimua also looks in a project virtualenv next to the running script or in
its parent directory (`.venv/lib/python*/site-packages`, or
`.venv/lib/pypy*/site-packages` for a PyPy venv, or `.venv/Lib/site-packages`
on Windows; e.g. the `.venv` created for the match tooling); python-chess is pure Python, so a CPython
venv's copy works under PyPy too.

**3. Point the engine at the tables** with the UCI options:

| Option | Default | Meaning |
|---|---|---|
| `SyzygyPath` | empty (off) | Table directory; several directories separated by `:` (`;` on Windows). Empty switches probing off |
| `SyzygyProbeLimit` | 7 | Probe positions with at most this many pieces (kings included); the effective limit is also capped by the largest table found |
| `SyzygyProbeDepth` | 1 | Minimum remaining search depth for probes inside the search |

```
setoption name SyzygyPath value /home/me/syzygy
isready
info string Syzygy: 145 WDL and 145 DTZ tables, up to 5 pieces (python-chess 1.11.2); probing <= 5 pieces, depth >= 1
readyok
```

A bad path or a missing python-chess is reported the same way
(`info string Syzygy: off (...)`) and the engine keeps playing without
tablebases. In `engines.json` (tournament.py) add
`"options": {"SyzygyPath": "/home/me/syzygy"}`; with match.py use
`--option1 SyzygyPath=/home/me/syzygy` (and/or `--option2`).

How they are used:

- **Root:** when the position on the board is in the tables, every legal
  move is ranked by its 50-move-rule-aware result (DTZ). A won position is
  played straight from the tables — mate in one if available, otherwise
  the move that reaches the next capture/pawn move/mate fastest — with no
  search. In a drawn or lost position only the moves that keep the best
  result are searched (for a loss, those that resist longest), and the
  reported score is the tablebase result. If a DTZ probe is impossible
  (no `.rtbz` files, or a table that a promotion or capture leads to is
  missing) the moves are ranked by WDL alone and the winning / drawing
  moves are searched instead; that ignores the 50-move counter, so keep
  complete sets of WDL *and* DTZ files.
- **Search:** right after a capture or pawn move (when the WDL tables are
  exact), a position in range is probed and scored as a win
  (`25000 - ply` cp), draw (0) or loss; results are cached. A win that the
  50-move rule turns into a draw ("cursed win") scores 0. `info` lines
  carry the standard `tbhits` field while tablebases are active.
- TB wins are reported as `score cp` around ±25000 rather than as fake
  mates; match.py and tournament.py adjudicate anything beyond ±700 cp as
  decisive, so they count as wins.

Licensing: Zimua is MIT-licensed and contains no python-chess code.
python-chess is GPL-3.0; it is an optional, separately installed
dependency that the engine imports at run time only when you enable
tablebases.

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
.venv/bin/python match.py --option1 SyzygyPath=$HOME/syzygy   # UCI option for e1
```

The runner plays color-swapped game pairs from a built-in opening book,
restarts both engines every 10 games and gives each fresh process the
same short warm-up (`--restart-every N`, `--warmup-nodes N`; `0`
disables), 
referees every move with python-chess (an illegal move or crash forfeits),
adjudicates lopsided and dead-drawn games early, and reports wins/losses/
draws with an Elo estimate, 95% confidence interval and likelihood of
superiority. Trust the verdict line: anything whose confidence interval
straddles zero needs more games, not enthusiasm.

Why the restarts: under PyPy each engine process settles at its own
speed for its whole life, depending on the positions it happened to see
first — two processes of the *same* engine were measured ~15% apart for a
whole match, which swung identical-engine matches from −106 to +44 Elo.
Restarting and warming up identically removes that (see
`matches/README.md`). A cheap check that a measurement is fair: play an
engine against an identical copy of itself (`--e1 a/main.py --e2
b/main.py` with two copies); the result should be 0 within its interval.

Every match's PGN and outcome is archived in [matches/](matches/) —
`matches/README.md` is the ledger of every experiment, including the
failures and what was learned from them.

The development workflow for every strength-affecting change:

1. Make the change in `main.py`.
2. `python tests.py --quick` — correctness first.
3. `.venv/bin/python match.py --games 200` against the frozen baseline —
   currently v1.11: releases up to v1.10 use only about half their
   thinking time, so a match against them mostly measures that.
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
- Each engine is restarted after every `--restart-every N` of its games
  (default 10; `0` = never) and every fresh process gets the same
  `--warmup-nodes` warm-up (default 20000 nodes on 5 positions), so no
  engine keeps a lucky or unlucky process for the whole tournament.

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

## Disagreement set (disagree.py)

`analyze_games.py` judges the moves that were *played*. `disagree.py`
turns the losses and draws into a fixed **test set** of positions where
the *current* Zimua and Stockfish disagree, so an eval or search change
can be measured in minutes before it goes to a match (the match stays
the verdict):

```sh
# Build: positions from the games Zimua lost or drew
.venv/bin/python disagree.py build tournaments/night1/all.pgn \
    --stockfish /usr/bin/stockfish --out sets/night1.jsonl
# Score the current engine, then a candidate, on the held-out half
.venv/bin/python disagree.py score sets/night1.jsonl
.venv/bin/python disagree.py score sets/night1.jsonl --evalfile new.nnue
.venv/bin/python disagree.py score sets/night1.jsonl \
    --engine versions/zimua-1.11.py --evalfile none   # 1.11 with HCE
```

For every position where a selected player (`--players`, default
"Zimua") is to move, after the book, in a game it lost or drew
(`--results loss,draw`), Stockfish (`--depth 18`; the SQLite cache is
shared with `analyze_games.py`) and the engine under test (`--engine`,
default `main.py`, fixed `--nodes 40000` so runs are reproducible) are
compared on the win% scale (Zimua's score divided by `--engine-scale
0.75` first):

- **eval gap** = win%(Zimua's search score) − win%(Stockfish); > 0 means
  Zimua is too optimistic. The static-eval gap is recorded as well.
- **move loss** = how much win% Zimua's chosen move gives up against
  Stockfish's (a second Stockfish search after Zimua's move).

A position is flagged when either reaches `--threshold` (10 win% points,
lichess' "mistake"); its **kind** is `eval` (the score is wrong),
`search` (the score is fine but the move is wrong) or `both`. Positions
the mover has already lost (< `--lost` 10 win%) are skipped. A
misjudgement lasts many moves, so consecutive flagged positions of one
side form a run, and only its **onset** is kept (with `run_len` and the
run's worst gap); at most `--max-per-game 3` runs per game.

Each game goes wholly to the `test` or the `train` **split** (a hash of
its moves; `--test-fraction 0.5`). `score` measures `test` by default;
use only `train` for training data or tuning, or the test numbers stop
meaning anything. Positions are auto-tagged with the phase, `closed` (≥ 3
pawns blocked head-on) and `quiet` (not in check, Stockfish's move is not
a capture/promotion); add your own tags (e.g. `outpost`, `bad-bishop`) to
a record's `tags` list. `build` prints the flag rate per tag over *all*
analysed positions (does Zimua really go wrong more in closed positions?);
`score` prints, per kind and tag: **solved** (now within the threshold
on what flagged the position), mean |gap|, mean signed gap (optimism),
mean |static gap|, best-move match with Stockfish and mean move loss
(`--json` saves it; `--no-move-loss` skips Stockfish).

Zimua runs in-process under the interpreter that runs `disagree.py`:
about 1 position/s per worker with CPython at 20k nodes; PyPy (with
python-chess installed for it) is faster.

## Playing on Lichess (lichess_bot.py)

`lichess_bot.py` connects Zimua to [lichess.org](https://lichess.org)
through the [Bot API](https://lichess.org/api#tag/Bot): it accepts
challenges that match its policy, plays each game with its own engine
process (`ziuma.sh`, so PyPy when available) and logs every move. It uses
only the Python standard library — run it with any `python3` (3.8+).

### 1. Create a BOT account and token

1. Register a **new** Lichess account for the bot. Bot accounts are
   separate from your own: an account can only be upgraded while it has
   **never played a game**, and the upgrade is **irreversible** (it can
   never play as a human again).
2. While logged in as the bot account, create a personal API token at
   <https://lichess.org/account/oauth/token> with the scope
   **`bot:play`** (add **`challenge:write`** if you want to send
   challenges with `--challenge` or use `--matchmaking`).
3. Put the token in a `.env` file in the repository (or the directory you
   run from):

   ```sh
   echo 'LICHESS_API_TOKEN=lip_xxxxxxxxxxxxxxxx' > .env
   chmod 600 .env
   ```

   `.env` is in `.gitignore` — never commit it. The token can also come
   from the `LICHESS_API_TOKEN` environment variable (takes precedence)
   or `--token-file PATH`. The bot never prints the token (the log shows
   only its first four characters, `lip_...`).
4. Upgrade the account once:

   ```sh
   python3 lichess_bot.py --upgrade-only   # asks you to type the username
   ```

   Without `--upgrade`, the bot refuses to play on a non-BOT account and
   says why.

### 2. Run it

```sh
python3 lichess_bot.py                                  # defaults
python3 lichess_bot.py --option SyzygyPath=~/syzygy     # with tablebases
python3 lichess_bot.py --min-base 60 --max-base 900 --no-bots --log-file bot.log
python3 lichess_bot.py --challenge SomeUser --tc 3+2    # also send one challenge
python3 lichess_bot.py --matchmaking                    # also challenge online bots
python3 lichess_bot.py --book masters                   # opening moves from the explorer
```

`--option NAME=VALUE` (repeatable) sets UCI options, checked against the
options the engine advertises (a typo stops the bot at startup — the
engine is started once to check). `~` in values is expanded.
`--move-overhead MS` (default 300) sets Zimua's `MoveOverhead` as a
safety margin for network latency unless you set it via `--option`.

**Challenge policy** (declined challenges get the matching Lichess
reason): standard chess only (`--allow-from-position` also accepts
custom-FEN games; other variants → `standard`); real-time clocks only
(correspondence / unlimited → `timeControl`); base time
`--min-base`..`--max-base` seconds (default 30..1800, `tooFast` /
`tooSlow`), increment `--min-inc`..`--max-inc` (default 0..30);
rated and casual (`--rated-only` / `--casual-only`); humans and bots
(`--no-bots` → `noBot`, `--no-humans` → `onlyBot`). At most
`--max-games` games at once (default **1**: Zimua uses a full CPU core
and the default 512 MB hash per game); further challenges get `later`.
`--max-total-games N` exits after N games.

**In a game** the bot re-sends the full move list to the engine every
move (`position startpos|fen ... moves ...`, then `go wtime btime winc
binc` from the Lichess clocks, minus local processing lag), so it is
robust to stream reconnects — the game stream is reopened automatically
with backoff, and games that are already running when the bot starts
(Lichess re-announces them) are resumed. One log line per move: move,
depth, score, time used, nodes, clock.

- **Draw offers**: accepted only when the engine's last score (its own
  point of view) is within ±`--draw-accept-cp` (default 15 cp) **and**
  the game is past move `--draw-after-move` (default 40); otherwise
  declined. The bot never offers draws itself.
- **Chat**: a greeting at the start (`--greeting`) and `gg` at the end
  (`--goodbye`) in the player chat; `--no-chat` disables both.
- **Opponent gone**: when Lichess reports the win can be claimed
  (`claimWinInSeconds` counts down to 0), the bot claims victory.
- **Engine problems**: if the engine cannot start, the game is aborted
  (resigned if abort is no longer allowed); if it crashes or hangs
  mid-game, the bot resigns and logs why — a game is never left without a
  move.
- **Lost or rejected move POSTs**: a move whose POST fails (network
  error, HTTP 429) or is rejected is never searched again. The bot waits
  for the next game state: if it shows the move was applied, or the game
  ended meanwhile, play simply goes on (or the game is finished). Only if
  the position stays unchanged with us to move is the same move posted
  again (after 1 s, 2 s, ...); after 3 rejections (6 network failures)
  on an unchanged position the bot resigns.
- **Rate limits**: on HTTP 429 the bot waits 60 s before retrying, as
  Lichess asks — except for move POSTs (our clock is running: retried
  after a few seconds as above) and hard-stop resigns. Accepting and
  declining challenges runs on its own thread, so a back-off there does
  not delay running games. Streams reconnect with exponential backoff
  (max 60 s).
- **Security**: the token is only sent to the `--server` host (https
  only; plain http just for localhost) and HTTP redirects are refused, so
  it is never forwarded to another host. The one exception is the opt-in
  opening book: if the opening explorer demands a login, the token is
  also sent to exactly `https://explorer.lichess.ovh` (see below).

**Stopping**: Ctrl+C (or SIGTERM) once = decline new challenges, finish
the running games (and games of challenges already accepted whose game
has not started yet), then exit. Twice = resign the running games and
exit immediately. The engine runs in its own process group, so the
terminal's Ctrl+C reaches only `lichess_bot.py` and the engine keeps
playing until the game is over.

### Matchmaking (challenging other bots)

Bots **cannot join the Lichess lobby / seek pool** — they only play
through challenges. With `--matchmaking` (off by default) the bot finds
games itself: whenever it has been idle for `--mm-idle` seconds (after
startup or after its last game), it fetches the online bots
(`GET /api/bot/online`), picks one near its own rating and challenges it.
Incoming challenges are still handled as usual.

```sh
python3 lichess_bot.py --matchmaking --mm-tc 3+2,5+3 --log-file bot.log
python3 lichess_bot.py --matchmaking --mm-rated --mm-rating-range 200 \
    --mm-block SomeBot,OtherBot
```

How it works:

- **One challenge at a time.** It never challenges while a game is in
  progress, while an accepted incoming challenge waits for its game, while
  an incoming challenge is being answered, or while stopping. If an
  incoming challenge is accepted while our own one is pending and that
  fills `--max-games`, our challenge is cancelled.
- **Opponent choice**: a random time control from `--mm-tc`; its speed
  (estimated duration `limit + 40 × increment`: < 30 s ultraBullet,
  < 180 s bullet, < 480 s blitz, < 1500 s rapid, else classical) selects
  the ratings compared. Candidates are online BOT accounts rated within
  ±`--mm-rating-range` of our own rating for that speed (from
  `/api/account`; if we have no rating there or only a provisional one,
  1500 is assumed and logged). Bots without a rating for that speed count
  as provisional 1500. Provisional bots are allowed, but the random choice
  is weighted 3:1 toward bots with an established rating. Never
  challenged: ourselves, `--mm-block` names, accounts marked closed or
  for a ToS violation, bots in their cooldown and (by default) the
  opponent of the previous game. If no time control finds a candidate it
  logs one line and tries again after `--mm-idle` (at least 15 s).
- **Answers**: accepted → the game is played as any other. Declined (the
  reason is logged), not accepted within `--mm-timeout` (then cancelled),
  or refused by Lichess → that bot is left alone for
  `--mm-decline-cooldown` seconds. After a decline or a refusal the next
  attempt (another bot) follows 15 s later — a "no" from one bot says
  nothing about the next. After a timeout or an error the wait is 15 s
  and doubles with every further one in a row (30 s, 60 s, ... up to 10
  minutes), resetting when a challenge is accepted. At most
  `--mm-max-per-hour` challenges (default 20) are sent per hour and at
  most `--mm-max-per-day` (default 180) in any 24 h, whatever happens:
  Lichess allows 200 challenges a day (`challenge.create.user`,
  declined and ignored ones included) and answers more with HTTP 429.
  Each `challenged ...` log line shows the count, e.g. `[challenge
  abc123; 37/180 today]`. The times are saved to `--mm-state-file`
  (default `lichess_bot_mm_state.json` next to the script; `none` =
  memory only), so a restart keeps the day's count; only this
  account's challenges of the last 24 h are restored.
- **Opponent at its daily bot cap**: Lichess allows 100 bot-vs-bot
  games per bot and day (`bot.vsBot.day`). A bot that has played its
  100 refuses our challenge with HTTP 400 and the time until its reset;
  it is not challenged again until then (at least
  `--mm-decline-cooldown`), and the next attempt follows 15 s later.
- **Validation at startup**: each `--mm-tc` entry must be a clock Lichess
  accepts (base 0, 15, 30, 45, 60 or 90 s or whole minutes up to 180;
  increment 0-60 s, so `1.2+0` is refused) and must be accepted by
  our own challenge policy (`--min-base`/`--max-base`/`--min-inc`/
  `--max-inc`, `--rated-only`/`--casual-only` vs `--mm-rated`);
  ultraBullet entries are dropped (bots may not play it). If none is
  left, or with `--no-bots`, the bot refuses to start. If Lichess still
  rejects a time control (HTTP 400 about the clock) it is dropped at run
  time (matchmaking stops when none is left) instead of being blamed on
  the opponent. `--mm-idle` below 10 s and `--mm-timeout` below 15 s are
  raised to those minimums (with a log line).
- **Rate limits / errors**: an HTTP 429 (on a challenge, its cancel or
  the online-bot list) pauses matchmaking (on its own thread: games and
  the event stream are never blocked). When Lichess says when the limit
  resets (`ratelimit.seconds` in the 429 body, e.g. a daily challenge
  cap), matchmaking waits exactly that long (at least 60 s, at most 24 h)
  and logs it, e.g. `rate limited (HTTP 429) challenging X (Lichess:
  limit 'challenge.bot.day' resets in 5h 12m 3s = 18723s): pausing
  matchmaking for 18723s (5h 12m 3s)`. Without that value the log shows
  what Lichess sent instead (`Lichess sent no ratelimit.seconds;
  response: ...`) and it waits at least 60 s, doubling on repeated 429s
  up to an hour. Lichess does not count a challenge refused that way
  (its limiter charges accepted requests only), so neither does the
  bot. It is the 200/day count:
  matchmaking then also waits until the oldest challenge this run sent
  in the last 24 h is a day old, when Lichess's count frees up. Every
  429 also logs a `429 debug:` line with the full response (status,
  headers, body). Fetching the online bots must finish
  within 15 s. HTTP 401/403 — typically a token without `challenge:write` —
  is explained once and disables matchmaking; incoming challenges are
  still accepted.
- **Uncertain challenges**: if a cancel fails (the opponent may just
  have accepted, or a 429 / network error), the challenge still counts
  as pending: no new challenge is sent, the cancel is retried, and if
  Lichess no longer knows it the bot waits up to 30 s for a `gameStart`
  and plays that game. If the answer to a challenge POST is lost, that
  bot is put in cooldown and the bot looks for our own challenge echoed
  on the event stream, so that it can be timed out and cancelled as
  usual. No other challenge goes out meanwhile.
- **Stopping**: Ctrl+C cancels a pending matchmaking challenge (a hard
  stop as well); a graceful stop also waits for (and plays) a game that
  was accepted just before the cancel.

| flag | default | meaning |
|---|---|---|
| `--matchmaking` | off | enable matchmaking |
| `--mm-tc LIST` | `3+2,5+3` | time controls (minutes+seconds), one picked at random per challenge |
| `--mm-rated` | casual | send rated challenges |
| `--mm-rating-range N` | 300 | opponent rating within our rating ± N |
| `--mm-idle SEC` | 60 | idle time before challenging (after start / last game; min 10) |
| `--mm-timeout SEC` | 60 | cancel a challenge not accepted in time (min 15) |
| `--mm-decline-cooldown SEC` | 3600 | leave a bot alone after it declined / ignored us |
| `--mm-avoid-repeat` / `--mm-allow-repeat` | avoid | (don't) challenge the previous opponent again |
| `--mm-block LIST` | — | usernames never to challenge (case-insensitive) |
| `--mm-max-online N` | 200 | how many online bots to fetch |
| `--mm-max-per-hour N` | 20 | hard cap on matchmaking challenges per hour |
| `--mm-max-per-day N` | 180 | hard cap on matchmaking challenges in any 24 h (Lichess allows 200) |
| `--mm-state-file PATH` | `lichess_bot_mm_state.json` | keeps the day's challenge times across restarts (`none` = memory only) |

Log lines: `matchmaking: challenged <name> (<rating>) <tc> casual|rated`
(a `?` after the rating = provisional), `... accepted our challenge`,
`... declined our challenge <id> (<reason>)`, `... not accepted within
60s: cancelled`.

**Etiquette**: other bots may decline for any reason (busy, time
control, rated/casual, not accepting bots) — that is normal, and the
cooldown makes sure a bot that declined or ignored us is not asked again
for an hour. Keep the defaults (one challenge at a time, a minute of idle
time, an hour of cooldown) or make them longer: Lichess rate-limits
challenge creation and may restrict accounts that spam challenges. Worst
case with the defaults (every bot declines at once): one challenge every
15 s until the hourly cap, never more than 20 per hour
(`--mm-max-per-hour`) nor 180 per day (`--mm-max-per-day`); with bots that do not answer at all, the gaps grow
from 15 s up to 10 minutes. Incoming challenges that the bot
declines do not restart the `--mm-idle` wait.

### Opening book (--book)

Off by default. With `--book masters` or `--book lichess` the bot plays
its first moves from the [Lichess opening
explorer](https://lichess.org/analysis#explorer) instead of searching:
before each of its moves it asks the explorer for the moves played in the
current position, drops those played fewer than `--book-min-games` times,
and picks one. That saves clock time in the opening and adds variety
(Zimua has no book of its own and would otherwise play the same opening
every game).

```sh
python3 lichess_bot.py --book masters                       # master games
python3 lichess_bot.py --book lichess --book-ratings 2200,2500 \
    --book-speeds blitz,rapid --book-max-ply 16
python3 lichess_bot.py --book masters --book-pick best      # always the main line
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--book {none,masters,lichess}` | `none` | explorer database: `masters` (over-the-board master games) or `lichess` (games played on Lichess) |
| `--book-max-ply N` | 20 | use the book only while fewer than N plies (half-moves) have been played |
| `--book-min-games N` | 50 | ignore moves played fewer than N times; if no move is left the game leaves the book for good |
| `--book-pick weighted\|best` | `weighted` | `weighted`: random move, probability proportional to its number of games; `best`: the most played move. The result (score) of a move is not used |
| `--book-speeds LIST` | `blitz,rapid,classical` | `--book lichess` only: game speeds (`ultraBullet,bullet,blitz,rapid,classical,correspondence`) |
| `--book-ratings LIST` | `2000,2200,2500` | `--book lichess` only: rating groups (`0,1000,1200,1400,1600,1800,2000,2200,2500`) |
| `--book-timeout SEC` | 2 | longest wait for one explorer lookup (wall clock, a login retry included; also never more than a tenth of our remaining clock) |
| `--book-min-clock SEC` | 20 | no lookups while our clock is below this |
| `--explorer-server URL` | `https://explorer.lichess.ovh` | explorer base URL (https; plain http only for localhost, e.g. tests) |

Each book move is logged as `1. e2e4  book: e2e4 (masters, 1234 games,
weighted)  clock 2:59`.

**When the book is used**: only in standard games that started from the
initial position (never in "From Position" games), only while the ply is
below `--book-max-ply` and our clock is at least `--book-min-clock`. The
explorer's move is checked for legality in the current position (castling
given as king-takes-rook, `e1h1`, is converted to `e1g1`) before it is
posted.

**Fallback — the book never costs a move**: any problem means the engine
plays this move instead. A timeout, HTTP error, malformed answer or
illegal move counts as a failure; after 3 failed lookups in a row the game
leaves the book. If no explorer move reaches `--book-min-games` (out of
book) the game leaves the book at once and stops querying. A lookup is
abandoned after `--book-timeout` seconds of wall-clock time however the
explorer behaves (even one that sends its answer a byte at a time); the
engine then plays the move. HTTP 429 (rate limited) pauses all book
lookups for 60 s (not configurable below that) — the engine plays
meanwhile, no move waits for the explorer. Answers with non-numeric or
non-finite game counts are ignored. Explorer answers are cached for the
session (bounded, least recently used dropped first), so repeated
openings cost no requests.

**Draw offers while in book**: book moves have no engine score, so the
score counts as unknown and draw offers are declined while the game is in
book (and until the engine has searched a move after the book).

**Token / login**: the bot asks the explorer anonymously first. Only if
the explorer answers 401 (or 403 asking for a login — the explorer may
require a Lichess login at times) does it repeat the request with
`Authorization: Bearer <your token>`, and from then on it sends the token
with every explorer request of the session (no anonymous attempt each
move). The token goes **only** to exactly `https://explorer.lichess.ovh`
(default port) or to a localhost test server, never to any other
`--explorer-server`; redirects are refused, so it can never follow one to
another host. If a login is needed but the token may not be sent, or the
explorer rejects it, the book is switched off for the session (logged
once) and the engine plays. The token is never logged.

**Explorer API assumptions** (tested only against a local fake,
`tests_support/fake_explorer.py`): `GET /masters?play=<UCI moves,
comma-separated>&moves=12&topGames=0` and `GET
/lichess?play=...&variant=standard&speeds=...&ratings=...&moves=12&topGames=0&recentGames=0`
answer JSON `{"white", "draws", "black", "moves": [{"uci", "san",
"white", "draws", "black", ...}, ...]}`; a move's number of games is
`white + draws + black`; `play` accepts standard UCI castling (`e1g1`);
the explorer may answer `uci` for castling as `e1h1` (handled); it answers
HTTP 429 when rate limiting. The explorer's usage limits are Lichess's to
set: keep `--book-max-ply` modest, and the cache keeps repeat traffic low.

### Recommended time controls

Zimua is a Python engine (~2-3 plies shallower than C engines at the same
time), and each move also costs an HTTP round trip. Blitz and rapid with
an increment suit it best, e.g. 3+2, 5+3, 10+5. Very fast games (bullet
without increment, under ~1 minute) mostly test network latency; raise
`--min-base` to 60 or more if it loses on time. Use PyPy (`pypy3` on the
`PATH`; `ziuma.sh` picks it up) — measured +269 Elo over CPython.

### Running it persistently

```sh
tmux new -s zimua 'python3 lichess_bot.py --log-file bot.log'   # or:
nohup python3 lichess_bot.py --log-file bot.log > /dev/null 2>&1 &
```

As a systemd user service (`~/.config/systemd/user/zimua-lichess.service`):

```ini
[Unit]
Description=Zimua Lichess bot
After=network-online.target

[Service]
WorkingDirectory=%h/ZimuaChessPython
ExecStart=/usr/bin/python3 %h/ZimuaChessPython/lichess_bot.py --log-file %h/ZimuaChessPython/bot.log
Restart=on-failure
RestartSec=30
# SIGTERM = finish the current game, then exit; allow time for that.
# KillMode=mixed: SIGTERM only to lichess_bot.py (the engine keeps
# running until the game ends); everything is SIGKILLed at the timeout.
KillMode=mixed
TimeoutStopSec=1800

[Install]
WantedBy=default.target
```

`systemctl --user daemon-reload && systemctl --user enable --now
zimua-lichess` (and `loginctl enable-linger $USER` to keep it running
while logged out). The token comes from the `.env` in the working
directory.

**CPU note**: don't run `match.py`, `tournament.py` or other searches on
the same machine while the bot plays — they compete for CPU, which
weakens the bot's play and skews the measurements.

### Lichess rules and API assumptions

- Read the Bot API docs (<https://lichess.org/api#tag/Bot>) and the
  Lichess terms of service before running it. What this client relies on:
  only BOT-titled accounts may use the Bot API (the upgrade does that);
  bots cannot use the lobby or create seeks, so they play only through
  challenges (incoming, or sent with `--challenge` / `--matchmaking`); bots can play both
  humans and other bots. Lichess sets further limits of its own (for
  example on which time controls or pairings bots may play rated) and
  they may change — when Lichess refuses an action the bot logs the
  error message it returned.
- Assumptions this client makes about the API (tested only against a
  local fake server, `tests_support/fake_lichess.py`): challenge time
  controls are `timeControl.limit` / `.increment` in **seconds**; game
  clocks (`wtime`, `btime`, `winc`, `binc`) are in **milliseconds**; the
  challenge id equals the game id of the game it starts; a game's
  `moves` are UCI, and king-takes-rook castling (`e1h1`) is converted to
  `e1g1` before it goes to the engine; the event stream re-sends
  `gameStart` for running games after a reconnect; `--challenge` sends
  `clock.limit` in seconds (Lichess accepts only certain values: 0, 15,
  30, 45, 60, 90 s or whole minutes).
- Matchmaking assumptions: `GET /api/bot/online?nb=N` streams NDJSON
  user objects (`id`, `username`, `title`, `perfs.<speed>.rating` /
  `.prov`, optional `tosViolation` / `disabled`); our own ratings are
  `perfs` in `GET /api/account`; `POST /api/challenge/{username}`
  answers with the challenge JSON (`{"id": ...}`, or wrapped as
  `{"challenge": {...}}` on older versions — both handled) and needs the
  `challenge:write` scope (401/403 otherwise); `POST
  /api/challenge/{id}/cancel` withdraws it; the answer comes on the event
  stream as `gameStart` (accepted; game id = challenge id),
  `challengeDeclined` (`declineReason` / `declineReasonKey`) or
  `challengeCanceled`; Lichess echoes our own challenge on the event
  stream as a `challenge` event (ignored); speeds use Lichess's estimated
  duration `limit + 40 × increment`; bots cannot play ultraBullet.
- Tests: `python3 tests_lichess.py` (no network, about 1.5 minutes; uses an instant
  fake UCI engine, and python-chess as move referee when installed).

## Puzzles (puzzles.py)

Lichess's whole puzzle database (several million rated, themed puzzles) is
a free download: https://database.lichess.org/#puzzles
(`lichess_db_puzzle.csv.zst`, about 250 MB). Bots cannot play rated
puzzles on the site, but the puzzles make an excellent offline tactics
test:

```sh
.venv/bin/python puzzles.py data/lichess_db_puzzle.csv.zst --sample 2000 \
    --movetime 1000 --report data/puzzles.md --failed data/puzzles-failed.csv
```

It samples puzzles evenly across rating bands (`--sample`, `--band`,
`--min-rating`/`--max-rating`, `--themes mateIn2,fork`, puzzles played
at least `--min-plays` times), lets the engine (`--engine`, default
`./ziuma.sh`; `--option NAME=VALUE`) solve them with a fixed
`--movetime`/`--depth`/`--nodes` per move on `--workers` parallel
processes (default: cores - 1), and reports the success rate per rating
band and per theme (weakest first), the failed puzzles with links, and an
**estimated puzzle rating**: the Lichess puzzle rating at which the
engine solves half the puzzles (a maximum-likelihood Elo fit, with a 95%
interval). Puzzle ratings are Lichess's own scale, and the estimate
depends on the time per move. A puzzle counts as solved when every
engine move matches the solution, or the engine delivers mate (as on
Lichess). `--failed` writes the misses in the same CSV format; re-test
them after a change with `puzzles.py data/puzzles-failed.csv --all`.
**Viewer.** Add `--web` to watch it in the browser at
http://127.0.0.1:8090 (`--host`/`--port` as for tournaments): one board
per worker with the engine's current line as arrows, plus success by
rating and the weakest themes so far. Add `--results data/run.json` to
save every puzzle's moves and search info; afterwards (or for any past
run) `puzzles.py --view data/run.json` opens the results browser: filter
by failed/solved, theme and rating, click a puzzle and step through it —
the solution is drawn in green, Zimua's move in red, Zimua's line in
blue, with its depth, score and line in standard notation.

```sh
.venv/bin/python puzzles.py data/lichess_db_puzzle.csv.zst --sample 2000 \
    --web --results data/puzzles-run.json
.venv/bin/python puzzles.py --view data/puzzles-run.json
```

Reading `.zst` needs Python 3.14+ or `pip install zstandard`; otherwise
unpack it with `zstd -d`. Don't run it alongside matches or tournaments
(it uses several cores).

## Tests

```sh
python tests.py           # full suite (~2-3 min)
python tests.py --quick   # skips the deepest perft counts (~20 s)
python3 tests_lichess.py  # lichess_bot.py against local fake servers (~1.5 min)
python3 tests_lichess.py book mm  # only tests whose name contains 'book' or 'mm'
.venv/bin/python tests_disagree.py  # disagree.py helpers (instant)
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
- Syzygy tablebases (only with python-chess installed and
  `ZIMUA_SYZYGY_TEST_PATH=/path/to/tables`, which needs at least KQvK,
  KRvK, KBNvK, KRvKB and KPvKP; otherwise skipped with a note): won
  KQvK/KRvK/KBNvK positions are converted against python-chess's perfect
  defence within the 50-move rule, KRvKB/KPvKP draws are held, cursed
  wins score as draws, in-search WDL scores, the UCI options (a bad path
  only produces an info string), and that the search is unchanged with
  tablebases off. `python tests.py --syzygy` runs just these.
