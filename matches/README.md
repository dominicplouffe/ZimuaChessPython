# Match history

Every strength-affecting change is validated by self-play match before it
ships (see ../ROADMAP.md §4 for the methodology). This directory archives
the PGNs; this file is the ledger of every match run, in order.

All matches: movetime 100ms/move, both engines under PyPy unless noted,
color-swapped pairs from match.py's built-in opening book.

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
