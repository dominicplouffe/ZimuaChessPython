# Zimua Improvement Roadmap

Status assessment of the engine and a prioritized backlog of improvements.
Each item has an ID so we can refer to it ("let's do E1"). Elo estimates are
rough, based on typical results reported for engines at this level — we
verify every change by match play (see [Testing methodology](#testing-methodology)),
and keep only what actually wins games.

---

## 1. Current state (implemented and verified)

| Area | What we have |
|------|--------------|
| Board | 0x88 mailbox, incremental Zobrist hashing, incremental eval/phase |
| Rules | Complete: castling, en passant (incl. pin edge cases), promotions, fifty-move, threefold repetition, stalemate, insufficient material — perft-verified against published counts and cross-validated move-by-move against python-chess |
| Search | Iterative deepening, negamax + alpha-beta, PVS, quiescence with delta pruning, transposition table, null-move pruning (R=3 static), LMR, check extension, killer + history ordering, MVV-LVA, mate-distance pruning, correct mate scores |
| Eval | Material + tapered PeSTO piece-square tables (incrementally maintained), tempo bonus |
| Draw handling | Repetition, fifty-move (with checkmate-on-100th-ply exception), insufficient material — inside the search |
| Protocol | UCI: `uci`, `isready`, `setoption`, `ucinewgame`, `position`, `go` (movetime / wtime / btime / winc / binc / movestogo / depth / nodes / infinite), `stop`, `quit`; search on a thread so `stop` is instant; `ThinkTime` and `MoveOverhead` options; debug commands `d`, `perft`, `eval` |
| Time management | movetime, fixed ThinkTime, clock budget `remaining/30 + 0.75·inc` capped at half the clock, don't-start-what-you-can't-finish iteration guard |
| Testing | `tests.py`: perft suite, incremental-state consistency over a search tree, tactics, draw rules, python-chess cross-validation, end-to-end UCI subprocess tests |

Baseline performance (M-series Mac, CPython): ~45–55k nodes/sec, depth ~8
from the start position in 2–3 seconds.

---

## 2. Backlog

### Tier 1 — Evaluation knowledge (biggest strength holes)

The search is complete for a classical engine of this class; the eval knows
only material and piece placement. These items teach it the concepts it
currently loses games over.

**E1. Passed pawns** — ✅ **DONE 2026-07-10, shipped in v1.1** — *measured: +72 Elo*
Implemented with incrementally-maintained per-color pawn bitboards and
precomputed passer masks (O(1) test per pawn), rank-scaled tapered bonuses
(mg 4→80, eg 12→140). Also fixed a pre-existing eval asymmetry (floor
division skewed negative scores by 1cp). Match verdict vs v1.0 (200 games,
PyPy, movetime 100ms): **+106 −65 =29, 60.2%, +72 Elo (95% CI +28..+119),
LOS 100% — GAIN.** The pawn bitboards are exactly the per-file data E3/E4
need, so those got cheaper. Values untuned; revisit magnitude in a later
tuning pass if E6 (pawn hash) lands.

**E2. King safety** — *Priority 2 · Impact: high (~+40–70 Elo) · Effort: medium*
Penalize a broken pawn shield in front of the castled king and count enemy
pieces attacking the king zone (the 8 squares around the king, weighted by
attacker type). Without this the engine happily weakens its own king and
doesn't fear building attacks. Midgame-weighted (taper to ~0 in endgame).

**E3. Pawn-structure penalties** — *Priority 3 · Impact: medium (~+20–30 Elo) · Effort: small*
Isolated pawns (no friendly pawn on adjacent files), doubled pawns.
Computed in the same pass as E1.

**E4. Piece-placement bonuses** — *Priority 4 · Impact: medium (~+20–30 Elo) · Effort: small*
Bishop pair bonus (+~30cp), rook on open / half-open file, rook on 7th rank.
All cheap lookups once E1's pawn-per-file data exists.

**E5. Mobility** — *Priority 8 · Impact: medium (~+20–40 Elo) · Effort: medium, costly at runtime*
Count pseudo-legal moves per piece (knights/bishops/rooks/queens), small
per-move bonus. Standard, but expensive in Python (roughly doubles eval
cost), which shrinks depth — must be match-tested to prove it's net positive
here. Deliberately lower priority than its textbook importance.

**E6. Pawn hash table** — *Priority 9 · Impact: speed only · Effort: small*
Pawn-structure terms (E1/E3) depend only on pawn placement, which changes
rarely; cache them under a pawns-only Zobrist key. Do after E1/E3 exist and
only if profiling shows pawn eval is hot.

### Tier 2 — Search efficiency (fewer nodes = more depth)

Our node rate is fixed by Python; the wins come from searching *fewer* nodes.

**S1. Reverse futility pruning (static-null-move)** — *Priority 5 · Impact: high (~+30–50 Elo) · Effort: tiny (~5 lines)*
At shallow depth, not in check, if `static_eval - margin·depth ≥ beta`, return
early. The single best value-per-line trick available to us.

**S2. Futility pruning** — *Priority 5 (pairs with S1) · Impact: high (~+30–50 Elo combined with S1) · Effort: small*
At depth 1–3, skip quiet moves when `static_eval + margin·depth ≤ alpha`
(never prune when in check, or checks/captures/promotions).

**S3. Aspiration windows** — *Priority 6 · Impact: medium (~+10–20 Elo) · Effort: small*
Start each iteration with a window of ±~40cp around the previous score;
widen and re-search on fail. 10–20% node reduction at the depths we reach.

**S4. SEE — static exchange evaluation** — *Priority 7 · Impact: medium (~+20–30 Elo) · Effort: medium*
Compute the material outcome of a capture sequence on one square. Used to
(a) prune losing captures in quiescence — where most of our nodes go — and
(b) order captures better than MVV-LVA. The swap algorithm is ~40 lines but
fiddly (x-ray attackers); needs careful testing.

**S5. Countermove heuristic + continuation history** — *Priority 11 · Impact: small (~+10–15 Elo) · Effort: small*
Extra quiet-move ordering signals keyed on the previous move. Cheap, modest.

**S6. Singular extensions, razoring, ProbCut, IIR** — *Priority: backlog · Impact: small at our depths · Effort: medium*
Elite-engine refinements that mostly pay off at depth 15+. Revisit only
after Tier 1–2 are done and match-tested.

**S7. Multi-threaded search (Lazy SMP)** — *Priority: won't do*
CPython's GIL serializes Python bytecode; threads would add overhead, not
speed. Only worth revisiting under a no-GIL Python or a rewrite.

### Tier 3 — Protocol & usability (no strength, better tool)

**U1. MultiPV** — *Priority 10 · Impact: analysis quality-of-life · Effort: medium*
`setoption name MultiPV value 3` → report the N best root moves each
iteration. Makes the engine far more useful in a GUI as an analysis engine.
Requires excluding already-reported root moves per pass and re-sorting.

**U2. Real Hash option** — *Priority 12 · Impact: correctness of long analysis · Effort: small*
Honor `setoption name Hash value <MB>`: size the TT by entry-count estimate
and evict (replace-by-depth or always-replace buckets) instead of the current
"clear everything at 4M entries" cliff, which throws away the whole tree
mid-analysis.

**U3. Richer `info` output** — *Priority 13 · Impact: cosmetic · Effort: tiny*
`seldepth` (deepest qsearch ply reached), `hashfull`, `currmove`/
`currmovenumber` during long root iterations. GUIs display these.

**U4. Pondering** — *Priority: backlog · Impact: effective-time gain in games · Effort: medium*
`go ponder` + `ponderhit`: think on the opponent's clock about their expected
reply. Meaningful in engine matches; irrelevant for analysis. Threading is
already in place, so this is mostly protocol state-machine work.

**U5. Smarter time management** — *Priority 14 · Impact: small (~+10–20 Elo in games) · Effort: small*
Stop early when the best move has been stable across iterations; extend
(within a hard cap) when the best move keeps changing or the score drops
sharply between iterations.

### Tier 4 — Big-ticket / environmental

**X1. Run under PyPy** — ✅ **DONE 2026-07-10** — *measured: ~3× nps, +269 Elo*
PyPy 3.11 installed via Homebrew; full test suite passes under it unchanged.
Benchmark: depth 10 vs depth 8 in the same 5s think (~154k vs ~55k nps —
the "~10×" folklore estimate was optimistic for this workload; ~3× is the
honest number, JIT warmup included). Match verdict (40 games, movetime
100ms, identical engine code): **+29 −3 =8, 82.5%, +269 Elo
(95% CI +172..+428), LOS 100%.** GUI wrappers (`ziuma.sh`,
`versions/*.sh`) now prefer `/opt/homebrew/bin/pypy3` with automatic
fallback to system Python; `snapshot.py` emits the same wrapper for new
versions. CPython remains fully supported. JIT caveat stands: the first
seconds of a game are slower while PyPy warms up.

**X2. Opening book** — *Priority: optional · Impact: variety, not strength · Effort: small–medium*
Standard practice is to let the GUI handle the book (Banksia can); building
Polyglot `.bin` reading into the engine is possible but redundant. Recommend:
configure a book in the GUI, skip in-engine.

**X3. Syzygy endgame tablebases** — *Priority: optional · Impact: perfect ≤7-man endgames · Effort: medium + multi-GB download*
Probe at search root / low-piece-count nodes. Matters mostly at long time
controls; a dependency and disk cost. Backlog until endgames are visibly the
weakest link.

**X4. Bitboards** — *Priority: won't do (in Python)*
The classic C-engine speedup. In Python the constant-factor overhead of int
objects eats most of the gain; a rewrite-sized change for a small win. PyPy
(X1) delivers more for none of the risk.

**X5. NNUE evaluation** — *Priority: won't do (in Python)*
Modern engines' neural-net eval needs SIMD-speed inference per node;
unreachable in pure Python at useful nps. A numpy-based hybrid is a research
project, not an increment.

---

## 3. Recommended priority order

| # | ID | Item | Why here |
|---|----|------|----------|
| 0 | X1 | ✅ PyPy (done: +269 Elo) | Free ~3× speed; multiplies the value of everything below |
| 1 | E1 | ✅ Passed pawns (done: +72 Elo, v1.1) | Biggest single eval blind spot |
| 2 | E2 | King safety | Second-biggest; stops self-inflicted king weaknesses |
| 3 | E3 | Isolated/doubled pawns | Same code pass as E1, cheap add-on |
| 4 | E4 | Bishop pair, rook on open file/7th | Cheap once pawn data exists |
| 5 | S1+S2 | Reverse futility + futility pruning | Best node-reduction per line of code |
| 6 | S3 | Aspiration windows | Small, reliable node savings |
| 7 | S4 | SEE pruning in quiescence | Attacks our largest node population |
| 8 | E5 | Mobility | Real gains but runtime cost — must match-test |
| 9 | E6 | Pawn hash | Speed-back for E1/E3/E5 if profiling says so |
| 10 | U1 | MultiPV | Turns Zimua into a real analysis tool |
| 11 | S5 | Countermove/continuation history | Small ordering gains |
| 12 | U2 | Real Hash option | Long-analysis correctness |
| 13 | U3 | info seldepth/hashfull/currmove | Cosmetic |
| 14 | U5 | Smarter time management | Small match gains |
| — | U4, X2, X3, S6 | Ponder, book, tablebases, exotic pruning | Backlog — pull in on demand |
| — | S7, X4, X5 | SMP, bitboards, NNUE | Won't do in pure Python |

Suggested batching for test-match efficiency: **(E1+E3)** one match,
**(E2)** one match, **(E4)** one match, **(S1+S2)** one match, then singles.

---

## 4. Testing methodology

Every strength-affecting change gets validated the way engine developers do
it — by playing the new version against the old one. The repo has its own
infrastructure for this:

- **`main.py`** — the development tip (identifies as `Zimua X.Y-dev`).
- **`versions/`** — immutable frozen snapshots (`versions/zimua-1.0.py`, ...),
  each fully self-contained. Created with `python snapshot.py <ver>`.
- **`match.py`** — self-contained match runner: color-swapped game pairs
  from a built-in opening book, python-chess refereeing, early adjudication
  of decided/dead games, Elo estimate with 95% CI and LOS, PGN output.
  Supports different interpreters per side (`--python1 pypy3`) for the
  PyPy comparison (X1).

The loop for every change:

```sh
# 1. edit main.py               (one change or one planned batch)
python tests.py --quick         # 2. correctness first
.venv/bin/python match.py --games 200 --movetime 100   # 3. vs frozen baseline
python snapshot.py 1.2          # 4. only on a GAIN verdict: new baseline
```

Ground rules:

1. `tests.py --quick` must pass before any match (correctness first).
2. 200 games minimum for a verdict; trust `match.py`'s confidence interval —
   a CI straddling zero means "more games", not "probably fine".
3. One change (or one planned batch) per match, so we know what helped.
4. Frozen versions are never edited. If a change regresses, `main.py` is
   fixed or reverted; the baseline stays.
5. Eval-term magnitudes (margins, bonuses) are guesses until tested —
   expect a tuning pass, not one-shot perfection.

(cutechess-cli remains an alternative runner if we ever want SPRT
stopping or matches against third-party engines.)
