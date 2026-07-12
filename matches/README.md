# Match history

Every strength-affecting change is validated by self-play match before it
ships (see ../ROADMAP.md §4 for the methodology). This directory archives
the PGNs; this file is the ledger of every match run, in order.

All matches: movetime 100ms/move, both engines under PyPy unless noted,
color-swapped pairs from match.py's built-in opening book.

Book history: matches #1–29 used a 30-line book (see the twin-match
amplification notice below). From #30 on, the book has 132 lines with
`--book-seed` shuffling.

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 1 | 2026-07-10 | 1.1-dev (identical code) | 1.0 | 6 | 2-2-2 | +0 | 50% | harness smoke test | match.py validated |
| 2 | 2026-07-10 | 1.1-dev on PyPy (X1) | 1.0 on CPython | 40 | 29-3-8 | +269 (+172..+428) | 100% | GAIN | PyPy became default interpreter (wrappers) |
| 3 | 2026-07-10 | 1.1-dev = E1 passed pawns | 1.0 | 200 | 106-65-29 | +72 (+28..+119) | 100% | GAIN | shipped as v1.1 |
| 4 | 2026-07-10 | 1.2-dev = E2v1 king safety (shield + zone-attack scan) | 1.1 | 100 (stopped early) | 25-66-9 | −151 (±~70) | ~0% | REGRESSION | E2v1 reverted; scan too slow, blocker-free attacks misjudge |
| 5 | 2026-07-10 | 1.2-dev = E2v2 shield only, batch 1 | 1.1 | 200 | 99-76-25 | +40 (−5..+87) | 96% | inconclusive | extended (see #6) |
| 6 | 2026-07-10 | same, batch 2 (pooled: 400 games, 183-149-68, +30, −1.4..+61, LOS 97%) | 1.1 | 200 | 84-73-43 | +19 (−24..+62) | 81% | inconclusive (pooled: just short) | shield kept in dev tip, batched with next change |
| 7 | 2026-07-10 | 1.2-dev = shield + E3 iso/doubled pawns | 1.1 | 200 | 87-80-33 | +12 (−32..+57) | 71% | inconclusive; E3 ≈ −18 by subtraction vs #5+#6 | E3 reverted |
| 8 | 2026-07-11 | 1.2-dev = shield + E4 bishop pair/rook files | 1.1 | 300 | 110-139-51 | −34 (−70..+2) | 3% | near-regression; E4 ≈ −60 by subtraction | E4 reverted; shield alone shipped as **v1.2** (rule: LOS 97% ≥ 95%, +30 ≥ +15, 400 games) |

| 9 | 2026-07-11 | 1.3-dev = S1+S2 futility pruning v1 (full-eval static) | 1.2 | 300 | 114-118-68 | −5 (−39..+30) | 40% | flat — node savings eaten by eval cost at interior nodes | retried with cheap fast_eval for pruning (see #10) |
| 10 | 2026-07-11 | 1.3-dev = S1+S2 v2 (fast_eval static) | 1.2 | 300 | 105-141-54 | −42 (−78..−6) | 1% | REGRESSION — cheap static misjudges (no pawn/king terms), pollutes TT | S1+S2 fully reverted; eval-based pruning shelved (needs fast+accurate eval this engine lacks) |
| 11 | 2026-07-11 | 1.3-dev = S3 aspiration windows (±40cp) | 1.2 | 300 | 131-111-58 | +23 (−12..+59) | 90% | positive lean, below ship bar | extended (see #12) |
| 12 | 2026-07-11 | same, batch 2 (pooled: 600 games, 283-205-112, +45, +20..+71, LOS 100%) | 1.2 | 300 | 152-94-54 | +68 (+32..+105) | 100% | GAIN (pooled CI fully positive) | shipped as **v1.3** |

| 13 | 2026-07-11 | 1.4-dev = S4 SEE-lite (skip losing captures on defended squares in qsearch) | 1.3 | 300 | 100-143-57 | −50 (−87..−15) | 0% | REGRESSION — approximation discards real tactics (recaptures, defender removal, sacrifices) | S4 reverted; full SEE deferred (expensive to do right in Python) |

| 14 | 2026-07-11 | 1.4-dev = S5 countermove heuristic | 1.3 | 300 | 123-115-62 | +9 (−26..+45) | 70% | too small to prove alone | kept in dev, batched with qsearch check evasions (see #15) |
| 15 | 2026-07-11 | 1.4-dev = S5 + qsearch check evasions | 1.3 | 300 | 107-117-76 | −12 (−46..+22) | 25% | evasion cost (in_check per qnode + evasion expansion) outweighed soundness gain | both reverted; dev tip = v1.3 engine exactly |
| — | 2026-07-11 | v1.4 released: v1.3 engine + UCI Hash option + seldepth/hashfull info (protocol only, no strength change; full suite + nps spot-check, no match needed) | | | | | | | |

| 16 | 2026-07-11 | capstone: v1.4 vs v1.1 (cumulative overnight progress) | 1.1 | 300 | 129-115-56 | +16 (−19..+52) | 81% | well below the naive +75 sum of shipped gains — true values likely at the low ends of their CIs | extended (see #17) |
| 17 | 2026-07-11 | capstone batch 2 (pooled: 600 games, 252-237-111, **+9, CI −16..+34, LOS 75%**) | 1.1 | 300 | 123-122-55 | +1 (−35..+37) | 53% | cumulative gain over v1.1 is small — winner's curse: gating on good-looking results systematically overstates point estimates | recorded honestly; no reverts (no version measured worse than its predecessor) |

| 18 | 2026-07-11 | tune: passed pawns ×1.5 | 1.4 | 300 | 135-111-54 | +28 (−8..+64) | 94% | strong positive lean | extended (see #21) |
| 19 | 2026-07-11 | tune: passed pawns ×0.67 | 1.4 | 300 | 114-124-62 | −12 (−47..+24) | 26% | negative lean — confirms gradient toward larger values | direction rejected |
| 20 | 2026-07-11 | tune: passed pawns ×2.0 | 1.4 | 300 | 112-126-62 | −16 (−52..+19) | 18% | overshoot — value curve peaks near ×1.5 | direction rejected |
| 21 | 2026-07-11 | tune: passed pawns ×1.5, batch 2 (pooled: 600 games, 288-212-100, **+44, CI +19..+70, LOS 100%**) | 1.4 | 300 | 153-101-46 | +61 (+25..+98) | 100% | GAIN (pooled CI fully positive) | ×1.5 values shipped as **v1.5** |

| 22 | 2026-07-11 | tune: shield ×1.5 (17/38) | 1.5 | 300 | 125-129-46 | −5 (−41..+32) | 40% | flat — stiffer shield not better | direction rejected |
| 23 | 2026-07-11 | tune: shield ×0.6 (7/15) | 1.5 | 300 | 183-60-57 | **+151 (+115..+191)** | 100% | huge — likely interaction: boosted passer values reward pawn advances that stiff shield penalties were vetoing | extraordinary result → confirmation batch + ×0 endpoint probe (see #24-25) |
| 24 | 2026-07-11 | tune: shield ×0.6, confirmation batch 2 | 1.5 | 300 | 110-132-58 | −26 (−61..+10) | 8% | **contradicts batch 1 by ~7σ → experiment invalid** | triggered the concurrency investigation below |
| 25 | 2026-07-11 | tune: shield ×0 (term disabled) | 1.5 | 300 | 173-83-44 | +108 (+71..+147) | 100% | quarantined (concurrent run) | to be re-run solo |

## ⚠️ CONTAMINATION NOTICE — matches #18–25 quarantined

Matches #18–25 were run **two at a time in parallel**. This machine has
**8 performance + 2 efficiency cores**; four engine processes plus two
referees exceed the P-cores, so one engine can be persistently scheduled
onto E-cores — an effective time-odds handicap worth ±100–150 Elo in a
random direction per launch. Proof: shield ×0.6 measured +151 (CI
+115..+191) and −26 (CI −61..+10) in two same-conditions batches —
non-overlapping intervals, impossible under valid sampling.

**Consequences:** the v1.5 ship decision (#18/#21) rests on contaminated
data and is being re-validated solo (#26). All #18–25 point estimates are
meaningless. Matches #1–17 ran solo and are unaffected.

**New rule: never run more than one match at a time on this machine.**

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 26 | 2026-07-11 | re-validation: v1.5 vs v1.4 (SOLO) | 1.4 | 300 | 104-150-46 | **−54 (−91..−18)** | 0% | REGRESSION — the ×1.5 passed-pawn values are genuinely worse; the concurrent-era "+44" was pure scheduler artifact | **v1.5 pulled** (files deleted, values reverted); version number 1.5 retired, never to be reused |
| 27 | 2026-07-11 | shield ×0 vs v1.4 (SOLO re-run of quarantined #25) | 1.4 | 300 | 173-79-48 | **+113 (+76..+152)** | 100% | replicates quarantined #25 almost exactly — the shield term is genuinely harmful in the current (post-aspiration) configuration, despite its legit +30 at v1.2 time | confirmation batch running (#28) before removing the term |
| 28 | 2026-07-11 | shield ×0 vs v1.4, solo confirmation batch 2 (pooled: 600 games, 337-162-101, **+104, CI +77..+131**) | 1.4 | 300 | 164-83-53 | +96 (+60..+134) | 100% | replicated — shield term genuinely ~−104 in the post-aspiration engine | shield removed entirely, shipped as **v1.6** |
| 29 | 2026-07-11 | capstone re-run: v1.6 vs v1.1 (SOLO) | 1.1 | 300 | 128-116-56 | +14 (−22..+50) | 78% | contradicts #27/28's magnitude → exposed the twin-match amplification effect (below) | v1.6 kept (simpler, non-negative evidence) but its "+104" claim retracted as magnitude |
| 30 | 2026-07-11 | capstone with 132-line book: v1.6 vs v1.1 (SOLO, book-seed 7) | 1.1 | 300 | 150-98-52 | **+61 (+25..+98)** | 100% | GAIN — with real opening diversity the cumulative progress is clearly positive; the old book's correlation had been suppressing capstone numbers (+14 → +61) | v1.6 stands as the strongest version, now on trustworthy evidence |

## ⚠️ Twin-match amplification (learned from #27-29)

Matches between **near-identical engines** (same code, one constant
changed) produce highly correlated games on our 30-line opening book: the
one small difference decides whole opening blocks the same way, variance
collapses, and modest true effects measure as ±100+ Elo. Matches #27/28
(+113, +96 for shield removal) are twin matches; the cross-version
capstone (#29) puts the same engine at +14 vs v1.1. **Treat twin-match
Elo numbers as direction-only. Fix before further tuning: expand the
opening book to 100+ lines (and consider random book sampling).**
All single-constant tuning results (#18-25, already quarantined for
concurrency) were twin matches too — doubly invalid.

## v1.7 idea-branch session (2026-07-11 night)

Workflow change: ideas from the research dossier are developed on `idea/*`
git branches off the `v1.7` integration branch and merged only on a
validated win; failures are renamed `dead/*` and kept as records. Match
candidates run from frozen file copies (never the working tree). match.py
gained `--nodes` (T4): fixed-node budgets are scheduler-immune — valid for
eval-shape/parameter changes only, blind to speed costs.

Benchmarked without a match (speed-only claims, fixed-depth bench with
SAME-TREE check, self-vs-self noise floor ±4%): **V2 pawn-eval caching —
dead in both designs.** Undo-stack incremental: 0.80–0.93× nps; memoized
on the pawn bitboards (two int compares per eval): 0.84–0.95×. E6's
lesson generalizes: under PyPy the passer loop is cheaper than any
bookkeeping wrapped around it.

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 31a | 2026-07-11 | N3 two-generation TT, first cut | 1.6 | 78 (aborted) | 22-34-22 | −54 (±~70) | — | flawed candidate | probe of the empty old-generation dict was pure per-node overhead (the TT never fills at 100ms/512MB, so rotation can't fire); guard added, aborted run discarded |
| 31 | 2026-07-11 | V3 = RFP + frontier futility, non-PV nodes only (S1+S2 third attempt) | 1.6 | 300 | 144-92-64 | **+61 (+26..+97)** | 100% | **GAIN** | merged to v1.7 branch. What changed vs the −5 v1 attempt: prune only at zero-width windows; eval cheaper post-shield-removal |
| 32 | 2026-07-11 | N4 = log-formula LMR table + history vote | 1.6 | 300 | 121-104-75 | +20 (−14..+54) | 87% | inconclusive | extended (batch 2) |
| 32b | 2026-07-11 | same, batch 2 (pooled: 600 games, 240-209-151, **+18, ~−6..+42, LOS ~93%**) | 1.6 | 300 | 119-105-76 | +16 (−18..+51) | 83% | inconclusive alone | batched with V3 into the v1.7 capstone (#34) per the extend-once rule |
| 33 | 2026-07-11 | N3 two-generation TT, fixed | 1.6 | 124 (stopped) | 45-52-27 | −20 (±~55) | — | cannot show benefit at this TC | stopped early by decision-relevance: at 100ms/512MB the table never fills, so the best possible outcome was "no harm". Branch kept (`idea/n3-tt-replacement-longTC`); revisit only with long-TC tournament evidence |
| 34 | 2026-07-11 | capstone: v1.7 = V3 + N4 combined | 1.6 | 300 | 111-120-69 | **−10 (−45..+24)** | 28% | batch fails its gate | ~70 Elo below V3 alone (≈2.8σ on the difference): N4's deeper reductions interact badly with V3's quiet-move futility (an interaction that already flipped an endgame test). **N4 reverted from v1.7** (branch → dead/); v1.7 engine verified byte-identical to the match-#31 candidate, so #31 stands as v1.7's verdict |

**Lesson (batching):** two individually-positive prunings of the same move
class (quiets) do not compose — measure combinations before shipping them.
The capstone gate caught it; ship nothing whose combined form was never
measured.

## Decision rules

- **GAIN** (ship + snapshot): 95% CI entirely above zero, **or** LOS ≥ 95%
  with a point estimate ≥ +15 over ≥ 300 games.
- **REGRESSION** (revert): CI entirely below zero, or clearly negative
  trend confirmed by early stopping.
- **Inconclusive**: extend once (pool batches), then either batch the change
  with the next item or revert it — never endlessly re-match a small term.

## Winner's curse (learned from matches #16-17)

Shipping only changes that measure well means shipped point estimates are
biased upward: the capstone (v1.4 vs v1.1) measured **+9** where the two
shipped gains' point estimates summed to +75. Individual gates were passed
honestly, but low ends of confidence intervals are closer to the truth than
midpoints. Future practice: treat the CI lower bound as the expected gain,
and consider a confirmation re-match before celebrating a number.
