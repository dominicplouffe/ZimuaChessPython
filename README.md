# Zimua Chess Engine

A complete UCI chess engine written in pure Python (no dependencies).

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

- Tapered midgame/endgame PeSTO piece-square tables,
  updated incrementally in make/unmake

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
at the `ziuma.sh` wrapper, which runs the engine under PyPy when installed
(`brew install pypy3`). PyPy searches ~3× faster, worth about two extra
plies and a measured **+269 Elo** over the same code on CPython.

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
- `eval` — static evaluation of the current position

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
