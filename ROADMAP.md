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
| Eval | NNUE since v1.8; v1.12: 768→64→1 with 8 material-indexed output buckets (ZNN2), trained on gen1+gen2+gen3 Stockfish-labelled self-play data (see X5, N1, N2). King-bucket inputs (ZNN3) supported but not shipped (N4). Fallback: material + tapered PeSTO piece-square tables + passed pawns (incrementally maintained), tempo bonus |
| Draw handling | Repetition, fifty-move (with checkmate-on-100th-ply exception), insufficient material — inside the search |
| Protocol | UCI: `uci`, `isready`, `setoption`, `ucinewgame`, `position`, `go` (movetime / wtime / btime / winc / binc / movestogo / depth / nodes / infinite), `stop`, `quit`; search on a thread so `stop` is instant; `ThinkTime` and `MoveOverhead` options; debug commands `d`, `perft`, `eval` |
| Time management | Since v1.11: movetime/ThinkTime use the full time; clock target `remaining/movestogo + 0.75·inc` (≤ ¼ clock), no new iteration after 0.6×target, hard abort at min(3×target, 0.35×remaining); aborted iterations keep their completed root moves; MoveOverhead 20 ms |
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

**E2. King safety** — ⚠️ **partially shipped (shield only), 2026-07-10**
v1 (pawn shield + blocker-free zone-attack units via a 64-square eval scan)
was a measured **REGRESSION**: −151 Elo at 100 games — the scan cost ~40%
nps and the blocker-free approximation misjudged positions. Reverted.
v2 (pawn shield only) measured +30 (CI −1.4..+61, LOS 97%) vs v1.1 and
shipped as v1.2 — but on 2026-07-11 it was measured at **≈ −104 Elo in the
post-aspiration engine** (two independent 300-game solo matches: +113 and
+96 for removing it) and was **removed in v1.6**. Either the original +30
was a winner's-curse fluke (its CI touched −1.4) or the term interacts
badly with aspiration windows. King safety in any form is back to being an
open problem; zone-attack units still await piece bitboards.

**E3. Pawn-structure penalties** — ❌ **tried and reverted 2026-07-10**
Isolated (−12/−15) + doubled (−8/−12) penalties in the E1 pawn pass.
Shield+E3 measured +12 Elo (200 games) where shield alone had measured +30
(400 games) — implying E3 ≈ −18 Elo at these magnitudes, probably
double-punishing structures the PSTs already discount. Reverted from the
dev tip. May return later at smaller values as part of a tuning pass.

**E4. Piece-placement bonuses** — ❌ **tried and reverted 2026-07-11**
Bishop pair (25/45), rook open file (25/10), half-open (12/6), 7th rank
(20/30), with incrementally-maintained rook bitboards. Shield+E4 measured
**−34 Elo (300 games, CI −70..+2, LOS 3%)** vs v1.1 where shield alone was
+30 — implying E4 ≈ −60 at these magnitudes. Implementation was verified
correct by state-consistency tests; the values themselves misled play.
Pattern across E3/E4: medium eval terms at textbook magnitudes stacked on
PeSTO PSTs hurt this engine — any retry needs much smaller values and/or a
proper tuning method. Rook-bitboard code archived in the session scratchpad.

**E5. Mobility** — *Priority 8 · Impact: medium (~+20–40 Elo) · Effort: medium, costly at runtime*
Count pseudo-legal moves per piece (knights/bishops/rooks/queens), small
per-move bonus. Standard, but expensive in Python (roughly doubles eval
cost), which shrinks depth — must be match-tested to prove it's net positive
here. Deliberately lower priority than its textbook importance.

**E6. Pawn hash table** — ❌ **tried and reverted 2026-07-11 (benchmark, no match needed)**
Caching pawn_structure + king_safety by bitboard-derived keys measured
+8% nps in middlegames but **−45% nps in endgames** (consistent across
runs) — the per-eval key construction and dict lookups cost more than the
terms they cache. Root cause: after E2 v1's revert the eval has no
expensive scan left; pawn/shield terms are already a handful of bit ops
under PyPy. Premise invalid until the eval grows heavy terms again.
Re-confirmed 2026-07-11 night ("V2", `dead/v2-pawn-eval-cache`): both an
undo-stack incremental design (0.80–0.93× nps) and a two-int-compare
memoized design (0.84–0.95× nps) benchmarked slower than just running
the passer loop every eval. Consider this door closed.

### Tier 2 — Search efficiency (fewer nodes = more depth)

Our node rate is fixed by Python; the wins come from searching *fewer* nodes.

**S1+S2. Reverse futility + futility pruning** — ✅ **DONE on the third
attempt 2026-07-11 (v1.7 branch, "V3")** — *measured: +61 Elo*
v1 with the full evaluator as the static: −5 Elo (300 games) — 43% node
reduction confirmed, but the interior-node eval calls cost as much time as
they saved. v2 with a cheap material-only `fast_eval`: **−42 Elo (300
games, CI −78..−6, REGRESSION)** — the cheap eval's blindness to pawn/king
terms (±100cp here) made pruning decisions confidently wrong and fed bad
scores into the TT. v3 (2026-07-11 night session): prune **only at non-PV
nodes** (zero-width windows) — RFP at depth ≤ 3 when `static − 100·depth ≥
beta`, frontier futility at depth ≤ 2 skipping quiets when `static +
130·depth ≤ alpha` (always searching one legal move so mate scores stay
exact). Match #31 vs v1.6: **+144 −92 =64 over 300 games, 58.7%, +61 Elo
(95% CI +26..+97), LOS 100% — GAIN.** The non-PV guard (and the cheaper
post-shield eval) is what the v1 attempt was missing. Margins are untuned
SPSA fodder.

**S3. Aspiration windows** — ✅ **DONE 2026-07-11, shipped in v1.3** — *measured: +45 Elo*
±40cp window around the previous iteration's score, reopening the failed
side fully on a fail-low/high (root refactored into `_root_search` to
support re-search). Match vs v1.2: **+283 −205 =112 over 600 games, 56.5%,
+45 Elo (95% CI +20..+71), LOS 100% — GAIN.** Beat its own estimate; the
first search change of the night to survive testing.

**S4. SEE — static exchange evaluation** — ❌ **SEE-lite tried and reverted 2026-07-11**
The cheap approximation (skip qsearch captures where attacker > victim and
the square is defended) measured **−50 Elo (300 games, CI −87..−15,
REGRESSION)** vs v1.3 — it discards real tactics (recapture sequences,
defender removal, sacrifices). Qsearch integrity beats qsearch size.
Full swap-algorithm SEE with x-rays remains open but is expensive to do
right in Python (repeated attacker scans per capture); revisit only with
piece bitboards.

**S5. Countermove heuristic + continuation history** — ❌ **tried and reverted 2026-07-11**
Countermove table measured +9 (300 games, LOS 70%) — too small to prove
alone; batched with qsearch check evasions the pair measured −12 (LOS 25%),
so both were reverted to keep the baseline honest. Qsearch check evasions
(a soundness fix — no standing pat in check) also cost more than it gained
at our depths: the per-qnode in_check() test is the same per-node-cost trap
as E2 v1/S1+S2. Continuation history untried.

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

**U2. Real Hash option** — ✅ **DONE 2026-07-11, shipped in v1.4**
`setoption name Hash value <MB>` (default 512, sized at ~150 bytes/entry)
now controls the TT cap. Eviction policy is still clear-on-full; smarter
replacement remains possible future work.

**U3. Richer `info` output** — ✅ **DONE 2026-07-11, shipped in v1.4**
`seldepth` and `hashfull` added to the per-depth info line (no measurable
nps cost). `currmove`/`currmovenumber` not done.

**U4. Pondering** — *Priority: backlog · Impact: effective-time gain in games · Effort: medium*
`go ponder` + `ponderhit`: think on the opponent's clock about their expected
reply. Meaningful in engine matches; irrelevant for analysis. Threading is
already in place, so this is mostly protocol state-machine work.

**U5. Smarter time management** — ✅ **basic fix DONE 2026-12-12, shipped in v1.11** — *measured: +236 Elo at 100 ms/move, +45 (CI −11..+104) on a 10+0.1 clock*
The engine used under half its time: it stopped starting iterations at
half the limit, discarded iterations the deadline cut off, and
MoveOverhead (50 ms) ate half of a 100 ms move. Now: no soft stop for
fixed time per move, soft/hard limits on a clock, completed root moves
of aborted iterations are kept, MoveOverhead 20 ms. Still open (below):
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

**X3. Syzygy endgame tablebases** — *Status: DONE (1.11-dev), optional · Impact: perfect ≤7-man endgames · Effort: medium + ~1 GB download for 3-4-5*
Implemented as an opt-in feature: the `SyzygyPath` / `SyzygyProbeLimit` /
`SyzygyProbeDepth` UCI options, probing through python-chess's
`chess.syzygy` (GPL, imported at run time only, never bundled; the engine
stays dependency-free with the option unset). Root: DTZ-ranked root moves,
won positions played straight from DTZ, drawn/lost positions searched over
the moves that keep the result (WDL-only ranking when DTZ cannot be probed). Search: cached WDL probes after zeroing
moves, scored `±(25000 - ply)` / 0. With `SyzygyPath` empty the search is
node-for-node identical to before (one `self.tb is not None` test per
node). Download/installation in README "Endgame tablebases". Strength not
yet measured: it matters mostly at long time controls and in games that
reach ≤5-piece endings; a match with `--option1 SyzygyPath=...` would
quantify it.

**X4. Bitboards** — *Priority: won't do (in Python)*
The classic C-engine speedup. In Python the constant-factor overhead of int
objects eats most of the gain; a rewrite-sized change for a small win. PyPy
(X1) delivers more for none of the risk.

**X5. NNUE evaluation** — ✅ **DONE 2026-12-09, shipped in v1.8** — *measured: +28 Elo (CI +2..+55) at 100 ms/move, ~+190 vs v1.7 at 60+1*
The old "won't do" assessment assumed Stockfish-sized nets. A small one
works in pure Python: 768 inputs per perspective → H hidden (CReLU) → 1,
integer-quantized, with the two accumulators updated incrementally in
make/unmake. Under PyPy an H=64 net costs ~15% more per node than the
hand-crafted eval. Pipeline: self-play positions (`nnue/datagen.py`),
Stockfish labels (`nnue/label_stockfish.py`), PyTorch training
(`nnue/train.py`); see nnue/README.md and matches #35–38.
Lessons: (1) the net must output the search's centipawn scale — an
unscaled Stockfish-labelled net lost ~180 Elo, the same net ×0.75 played
level (`--cp-scale 0.75`); (2) H=32/64/128 were within noise of each
other; (3) the gain grows with time control.

---

## 3. Status board (updated 2026-07-11 after the overnight session; X5/N1/N2/N4 rows 2026-12-11)

| ID | Item | Outcome |
|----|------|---------|
| X5 | NNUE evaluation | ✅ v1.8: H=64 net, +28 Elo (600 games, CI +2..+55) at 100 ms; ~+190 vs v1.7 in a 60+1 round-robin (all net sizes +145–190) |
| N1 | NNUE output buckets (+ more data) | ✅ v1.9: B=8, ~3.1M positions, +62 Elo vs v1.8 (600 games, CI +37..+88); buckets vs data share not separated |
| N2 | Second-generation data (gen2 from v1.9's own games) | ✅ v1.10: +115 Elo vs v1.9 (600 games, CI +89..+141) |
| U5 | Time management (basic) | ✅ v1.11: +236 Elo at 100 ms (137 games), +45 on 10+0.1 clock (100 games) |
| N2 | Third-generation data (gen3 from the v1.10/v1.11 net, depth-11 labels) | ✅ v1.12: +44 Elo vs v1.11 (600 games, CI +20..+69); the same data at depth 9 was −94 |
| N4 | King-bucket inputs (HalfKA-style, ZNN3) | ⏸ built; KB=4 measured ~45 Elo below the same net without it at current data size — parked |
| — | Wider net H=128 (with buckets) | ❌ −30 vs v1.9 (300 games) — width is not the lever at this speed |
| X1 | PyPy | ✅ +269 Elo measured; default via wrappers |
| E1 | Passed pawns | ✅ +72 Elo, shipped v1.1 |
| E2 | King safety | ❌ shield shipped v1.2 (+30), removed in v1.6 — removal direction confirmed twice but the "+104" magnitude was twin-match amplification (see matches/README.md); true effect likely modest. Zone-attack v1 was −151. King safety fully open |
| S3 | Aspiration windows | ✅ +45 Elo (600 games), shipped v1.3 |
| U2/U3 | Hash option, seldepth/hashfull | ✅ shipped v1.4 (protocol only) |
| E3 | Isolated/doubled pawns | ❌ ≈ −18, reverted |
| E4 | Bishop pair / rook files | ❌ ≈ −60, reverted |
| S1+S2 | Futility pruning | ❌ −5 / −42 (two variants), reverted |
| S4 | SEE-lite qsearch pruning | ❌ −50, reverted |
| S5 | Countermove (+ qsearch check evasions) | ❌ +9 unprovable alone; batch −12, both reverted |
| E6 | Eval caches / pawn hash | ❌ −45% endgame nps, reverted (eval already cheap) |

**v1.7 idea-branch session (2026-07-11 night, from the research dossier):**

| ID | Item | Outcome |
|----|------|---------|
| T4 | match.py `--nodes` (fixed-node, scheduler-immune matches) | ✅ merged to v1.7 (harness only; eval-shape tests only, blind to speed) |
| V3 | S1+S2 third attempt: RFP + frontier futility, non-PV only | ✅ **+61 (CI +26..+97), 300 games — GAIN**, in v1.7 |
| V2 | Pawn-eval caching (incremental + memoized designs) | ❌ 0.80–0.95× nps in both designs, dead (E6's lesson generalizes) |
| N4 | Log-formula LMR + history vote | ❌ +18 pooled alone (CI ~−6..+42, unprovable); capstone with V3 measured −10 vs V3's +61 → harmful interaction with futility, reverted |
| N3 | Two-generation TT (no more clear-on-full) | ⏸ unmeasurable at 100ms (table never fills); branch `idea/n3-tt-replacement-longTC`, revisit at long TC |

Session lessons: (4) two prunings of the same move class don't compose —
gate every batch on a combined capstone; (5) freeze match candidates as
file copies, never run the working tree (branch switches corrupt matches
on engine restart); (6) benchmark speed claims with a SAME-TREE fixed-depth
bench and a self-vs-self noise floor before spending a match on them.

**Meta-lessons of the session** (read before attempting more):
1. In this engine at ~100ms/move, anything that adds per-node or per-eval
   cost lost every time; the two wins that shipped (aspiration windows,
   pawn shield) both cost ~nothing per node. Cheap-and-sound beats
   knowledgeable-and-slow at these depths.
2. **Winner's curse**: shipping only what measures well biases reported
   numbers upward — use CI lower bounds as expectations.
3. **The measurement instrument matters as much as the change**: the
   original 30-line opening book produced correlated games that amplified
   twin-match effects to ±100+ and suppressed cross-version capstones.
   With the 132-line book (2026-07-11), the honest cumulative standing is
   **v1.6 vs v1.1 = +61 Elo (CI +25..+98)** — real progress that the old
   instrument had been hiding. All pre-book-expansion Elo numbers
   (matches #1–29) carry extra uncertainty beyond their printed CIs.

**Still open, roughly in order of promise:**

| Item | Notes |
|------|-------|
| ~~N1 NNUE output buckets~~ | Done: shipped in v1.9 (+62 vs v1.8). Open question: how much came from buckets vs data — a `--buckets 1` control on the same data would tell |
| **N2 More / better NNUE data** | gen3 shipped in v1.12 (+44 vs v1.11, depth-11 labels; at depth 9 the same positions measured −94). Next: relabel gen1 (3.5M positions, still depth 9) at depth 11 — labelling only, no new self-play; then gen4 from the v1.12 net at depth 11. Tried and dropped: 139k middlegame positions seeded from Zimua's Lichess games (−60, ledger #45–46) |
| **N4 King buckets** | Code ready (`--king-buckets`, `--init-from`); retry when the dataset is several times larger (or with 8+ buckets) |
| **N3 Retune search margins for the net** | Lower priority after the v1.9 analysis (only ~10% of errors were search misses within Zimua's depth) |
| **T1 Texel tuning on the matches/ archive** | Highest expected value in the dossier: fit PSTs/passers/values by logistic regression on own games (+ Stockfish-labeled positions), zero runtime cost. The `--nodes` match mode (T4) exists to validate the result cheaply |
| U1 MultiPV | Analysis usability; no strength claim, no per-node cost |
| U5 Smarter time management (stability) | Basic fix shipped in v1.11 (+236 @100 ms). Next: stop early when the best move is stable, extend when it keeps changing; measure on a clock (tournament.py) — match.py movetime cannot |
| Value tuning of existing terms | PASSED_/SHIELD_ magnitudes are guesses that happened to win; a systematic sweep could add real Elo without new cost |
| U4 Ponder | Protocol state machine; free strength in GUI games |
| E5 mobility, full SEE, X2 book | All carry the per-node-cost risk or big dependencies; attempt only with a plan to beat the meta-lesson |
| S7 SMP, X4 bitboards | Won't do in pure Python |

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
