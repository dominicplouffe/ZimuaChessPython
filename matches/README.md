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

## NNUE evaluation → v1.8 (2026-12-08/09)

Nets: 768→H→1 dual-perspective NNUE trained by `nnue/train.py` on Zimua
self-play positions (`nnue/datagen.py`, ~3.97M recorded) re-scored by
Stockfish at depth 9 (`nnue/label_stockfish.py`). The nets below used
~1.8M labelled positions. Candidate is always the dev tip (main.py) with
the given net in `nnue/zimua.nnue`; every match log from #36 on shows the
net in use (`eval: NNUE ... (H=..)`). Matches #35 and #36–38 ran on the
4-core training machine; #35a–h on a separate 4-core cloud container.
PGNs for #36–38 are on the training machine (B batch 2's file was
overwritten by a later run).

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 35- | 2026-12-08 | gen1 net, H=32, unscaled | 1.3 | 300 | 123-135-42 | −14 (−51..+23) | 23% | **quarantined** | ran while Stockfish labelling used all 4 cores (load ~6.7); results meaningless — see lesson 2 |
| 35 | 2026-12-08 | gen1 net, H=32, unscaled (idle machine) | 1.7 | 15 (stopped) | 2-12-1 | ≈ −280 | — | REGRESSION | triggered the diagnosis below |
| 35a | 2026-12-08 | same net (reproduction, container) | 1.7 | 100 | 20-68-12 | −182 (−263..−116) | 0% | REGRESSION | reproduced; node counts identical to the training machine |
| 35b | 2026-12-08 | dev tip without a net (HCE) | 1.7 | 100 | 43-34-23 | +31 (−29..+93) | 85% | sanity: OK | nothing else regressed |
| 35c | 2026-12-08 | same net, 5000 nodes/move both sides | 1.7 | 100 | 40-47-13 | −24 (−90..+40) | 23% | — | at equal nodes the net was ~level (misread at first as "speed is the problem") |
| 35d | 2026-12-08 | same net, output ×0.75 | 1.7 | 100 | 42-44-14 | −7 (−71..+57) | 41% | **scale is the problem** | ×0.75 recovered ~175 Elo at identical speed |
| 35e | 2026-12-08 | same net, RFP + frontier futility off | 1.7 | 100 | 18-71-11 | −205 (−290..−137) | 0% | futility not the cause | — |
| 35f | 2026-12-08 | same net, output ×0.6 | 1.7 | 100 | 31-48-21 | −60 (−124..+1) | 3% | too small | — |
| 35g | 2026-12-08 | same net, output ×0.9 | 1.7 | 100 | 37-50-13 | −45 (−112..+18) | 8% | too large | 0.75 best of 0.6/0.75/0.9/1.0 |
| 35h | 2026-12-08 | same net, aspiration 40→60, delta margin+values ×1.5 | 1.7 | 100 | 31-52-17 | −74 (−141..−12) | 1% | partial | widening margins helps less than scaling the net → `train.py --cp-scale` |
| 36 | 2026-12-08 | net A: H=32, `--cp-scale 0.75 --wdl 0.1` | 1.7 | 300 | 129-120-51 | +10 (−25..+47) | 72% | inconclusive | scale fix confirmed (−182 → +10); tried bigger nets |
| 37 | 2026-12-08 | net B: H=64, same settings (book seed 1) | 1.7 | 300 | 161-105-34 | +66 (+29..+104) | 100% | GAIN (batch) | confirmation batch |
| 37b | 2026-12-08 | net B, batch 2 (book seed 2) (pooled: 600 games, 287-238-75, **+28, CI +2..+55, LOS ~98%**) | 1.7 | 300 | 126-133-41 | −8 (−45..+29) | 33% | pooled GAIN | batches differ by ~2.7σ — winner's curse on batch 1 |
| 38 | 2026-12-09 | net C: H=128, same settings (book seed 2) | 1.7 | 300 | 149-113-38 | +42 (+5..+80) | 99% | GAIN (batch) | — |
| 38b | 2026-12-09 | net C, batch 2 (book seed 1) (pooled: 600 games, 304-214-82, **+53, CI +27..+79**) | 1.7 | 300 | 155-101-44 | +63 (+27..+101) | 100% | pooled GAIN | — |

Pooled figures for #37b and #38b were computed from the summed W-L-D with
match.py's method.

**Round-robin, 60+1 (tournament.py, ~75–82 games per net, partial
standings):** 1.8.64 76% (+188), 1.8.32 70% (+147), 1.8.128 67% (+144);
best hand-crafted versions 1.4 and 1.7 at +1/−2 (field-relative Elo).
Every net version beat every hand-crafted version by a margin far outside
the ±~90 per-engine uncertainty; the order among the three nets was
within noise (head-to-heads of 9–11 games).

**Release:** v1.8 = net B (H=64). Its 600-game pooled result passes the
GAIN rule; sizes 32/64/128 were indistinguishable (the 100 ms matches
favoured 128, the 60+1 round-robin 64), so the cheaper H=64 shipped. The
experimental snapshots 1.8.32/1.8.64/1.8.128 were removed; 1.8.64 became
1.8.

### v1.9: output buckets (2026-12-09/10)

Net E64: H=64 with 8 material-indexed output buckets (`--buckets 8`,
ZNN2), same `--cp-scale 0.75 --wdl 0.1`, trained on ~3.1M labelled
positions (61.8k validation positions at the 2% split; v1.8 used ~1.8M).
Every bucket had 5–9k validation positions; validation loss was lowest
near bare kings and the start position and highest in the middlegame
(18–25 pieces). Baseline: the v1.8 release itself.

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 39 | 2026-12-09 | net E64: H=64, B=8, ~3.1M positions (book seed 1) | 1.8 | 300 | 162-81-57 | +96 (+61..+134) | 100% | GAIN (batch) | confirmation batch |
| 39b | 2026-12-10 | same, batch 2 (book seed 2) (pooled: 600 games, 294-188-118, **+62, CI +37..+88, LOS 100%**) | 1.8 | 300 | 132-107-61 | +29 (−6..+65) | 95% | pooled GAIN | shipped as **v1.9** |

The gain mixes two changes (buckets and ~70% more data); the 1-bucket
control on the same data (`--buckets 1`) was not run, so their shares are
unknown. Expect roughly the CI lower bound (~+37) per the winner's-curse
lesson.

**Observation (book seed):** in all three confirmed pairs, the book-seed-1
batch scored higher than the seed-2 batch: B +66 vs −8, C +63 vs +42,
E64 +96 vs +29. With 132 book lines and 150 pairs, both seeds cover
nearly the same openings, so each difference is plausibly noise (≈0.8–2.8σ),
but three in the same direction is worth watching. Pool batches; never
ship on a seed-1 batch alone.

### v1.10: second-generation data (2026-12-10/11)

Game analysis of v1.9 (`analyze_games.py`, 60 tournament games,
Stockfish depth 14) found 84% of its mistakes and blunders positional,
concentrated in middlegame buckets 4-6, with no short-think errors —
pointing at the evaluation, not search or time. Three responses were
tried, each a 300-game match against the v1.9 release (candidates all
report "Zimua 2.0-dev" in the PGNs; the dev tip was renamed 1.10-dev
afterwards):

- **F128:** H=128, B=8 on the v1.9 data — more capacity.
- **K4:** H=64, B=8, `--king-buckets 4` (king-relative inputs, ZNN3),
  warm-started from v1.9 (`--init-from`), trained on gen1 + gen2.
- **G64:** H=64, B=8, no king buckets, warm-started from v1.9, trained on
  gen1 + gen2 — the control for K4.

gen2 = self-play positions from the v1.9 net (`datagen.py --eval`),
Stockfish-labelled. K4 and G64 were also the first nets trained with the
feature transformer fake-quantized (float-vs-integer error ≤ ~1 cp, was
up to ~20 cp after fine-tuning), and the candidate's dev-tip code runs
~20% faster than frozen v1.9 at the start position (same search, same
node counts) — part of every gain below.

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 40 | 2026-12-10 | F128: H=128, B=8, v1.9 data | 1.9 | 300 | 103-129-68 | −30 (−65..+4) | 4% | inconclusive, leaning loss | dropped (width again not the lever) |
| 41 | 2026-12-11 | K4: H=64, B=8, KB=4, gen1+gen2 (book seed 1) | 1.9 | 300 | 155-83-62 | +85 (+50..+122) | 100% | GAIN (batch) | superseded by G64; not confirmed |
| 42 | 2026-12-11 | G64: H=64, B=8, gen1+gen2 (book seed 1) | 1.9 | 300 | 168-61-71 | +130 (+95..+167) | 100% | GAIN (batch) | confirmation batch |
| 42b | 2026-12-11 | G64, batch 2 (book seed 2) (pooled: 600 games, 332-141-127, **+115, CI +89..+141, LOS 100%**) | 1.9 | 300 | 164-80-56 | +100 (+64..+138) | 100% | pooled GAIN | shipped as **v1.10** |

**Reading:** on identical openings G64 beat K4 by ~45 Elo (≈1.7σ):
with a few million positions, 4 king buckets cost more (≈10–20% speed,
data split four ways) than they gave. The gain came from what K4 and G64
share — mainly the gen2 data from the current net's own games. The two
G64 batches agreed (book seed 2 did not fall away this time). King
buckets are kept in the code and parked until the dataset is several
times larger.

### Measurement fix: engine restarts + identical warm-up (2026-12-12)

Identical-engine controls (the same main.py and net as e1 and e2, 200
games, 100 ms) should land near 0 ± ~22 Elo. They did not:

| control | before (one process each, whole match) | after (`--restart-every 10` + warm-up) |
|---|---|---|
| book seed 1 | **−106** (−151..−63) | −5 (−49..+38) |
| book seed 2 | +10 (−31..+52) | −10 (−53..+32) |
| book seed 3 | **−56** (−102..−12) | +30 (−12..+72) |
| earlier control (Syzygy run) | +44 (+2..+86) | — |
| instrumented 100 games | e1 process 16% faster all match | speed ratio 1.00 (blocks 0.97–1.04); −53 (−117..+9) |

Cause: PyPy compiles each process's hot code from the positions it sees
first; two processes of the same engine that warmed up differently ran
~15% apart for their whole life (a fresh-process benchmark with identical
warm-ups showed only ±3–5%). Which slot got the faster process varied per
match, so every match carried a hidden extra error of roughly ±60 Elo
(not a fixed e1 bias). Fix (match.py and tournament.py): both engines
run the same node-limited warm-up after every start and restart every
10 games. All matches before this fix (#1–42) carry that extra error;
pooled two-batch results (v1.9 +62, v1.10 +115) are large enough to
stand, narrow single-batch ones less so.

### v1.11: time management (2026-12-12)

The engine used ~46 ms of a 100 ms move (half-limit stop rule, discarded
aborted iterations, 50 ms MoveOverhead). Fixed (see ROADMAP U5); same
v1.10 net on both sides; restart-corrected match.py. #43 batches were cut
short by container restarts (games completed before each restart).

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 43 | 2026-12-12 | time management, 100 ms/move (book seeds 1 and 2) | dev tip before the fix | 137 (68+69) | 95-14-28 | **+236 (+181..+304)** | 100% | GAIN | — |
| 44 | 2026-12-12 | same, 10+0.1 clock (tournament.py, 100 games) | dev tip before the fix | 100 | 41-28-31 | +45 (−11..+104) | 94% | positive, smaller as expected (unused clock time is not lost) | no time forfeits; shipped as **v1.11** |

v1.11 = the v1.10 net + this fix. Releases up to v1.10 still waste half
their time, so matches against them mostly measure this fix: compare
future changes against v1.11.

**Lessons:**
1. **An eval's scale is part of its interface.** Search margins tuned for
   one eval silently mis-prune with another. Stockfish-labelled scores
   (and a net trained on them) run ~1.3–1.5× larger than the HCE where it
   matters (material imbalances), even though a regression over mostly
   balanced positions said 104 cp/pawn. Check scale by match, not by
   averages.
2. **Never measure while anything else runs.** Labelling on all cores
   produced match #35- and speed benchmarks that were pure noise (same
   lesson as #24–25, again).
3. **Equal-node matches can mislead about pruning.** #35c (equal nodes)
   suggested speed was the problem; #35d (same speed, rescaled) showed it
   was scale. Over-aggressive pruning costs less in a node-limited match.
4. **Confirm big batch results** — #37 (+66) pooled to +28.
5. **Gains grow with time control**: +28–53 at 100 ms, ~+145–190 at 60+1.
6. **Data from the current net's own games beat more capacity and new
   inputs** (v1.10: +115 vs F128 −30 and K4 +85). Analyse games first
   (`analyze_games.py`), then fix what they show. *Correction
   (2026-12-25):* #42 changed three things at once (gen2 data, the first
   quantization-aware training, and ~20% faster code than frozen v1.9),
   so the +115 was never shown to come from the data alone. Adding data
   was first measured cleanly in #45–48 (see v1.12).
7. **Control the instrument.** Identical-engine matches are a cheap
   check that a measurement is fair; they exposed per-process JIT speed
   luck worth ±60 Elo per match. Restart engines and warm them up
   identically.
8. **Check how the time is actually used.** A per-move wall-time log
   showed under half of each move being searched — one of the largest
   gain of the project came from using it.

### Middlegame data from Lichess games (2026-12-21)

Stockfish analysis of Zimua's first 300 Lichess games (blitz, against bots)
put most of the lost rating in quiet positions with 21–26 men, and mostly
in the evaluation: given 4× the time it still misplayed 19 of its 40 worst
moves, rating them ~1.3 pawns better than Stockfish did. Response: add
positions like those to the training data (`nnue/pgn_positions.py`,
`datagen.py --start-fens --min-men 15 --max-men 28`, and `epd_suite.py`
for the mistakes suite: added in commit 5a20035, removed again after this
result; take them from that commit to retry).

Data ("lichess-mg"): 139,131 positions from ~6,800 self-play games of the
v1.10/v1.11 net at 1500 nodes (±25%), started from 9,814 positions of the
300 games (18–30 men), recorded only at 15–28 men, labelled by Stockfish
16 at **depth 12** (gen1/gen2: depth 9). The 8,663 real positions were
left out (they hold the EPD suite's positions).

Both nets: H=64, B=8, `--cp-scale 0.75 --wdl 0.1`, warm-started from the
v1.11 net (`--init-from nnue/zimua.nnue`), 20 epochs. The control differs
only by leaving lichess-mg out. Baseline in both matches: main.py with
`EvalFile=versions/zimua-1.11.nnue`, so only the net differs.

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 45 | 2026-12-21 | net: gen1 + gen2 + lichess-mg (book seed 1) | v1.11 net | 300 | 88-125-87 | **−43 (−77..−10)** | 1% | REGRESSION | not shipped |
| 46 | 2026-12-21 | control: gen1 + gen2 only, same recipe (book seed 1) | v1.11 net | 300 | 129-111-60 | +21 (−14..+56) | 88% | inconclusive | extend once (book seed 2) before batching or dropping |

**Reading:** the retraining recipe is not the cause (#46 is level or
slightly up), so the lichess-mg data cost ≈ 60 Elo (#45 vs #46, measured
indirectly against the same baseline). On the 108-position suite of
Zimua's Lichess mistakes (`epd_suite.py`, 6 s a position), the candidate
solved 35 and avoided the game move in 62, against the control's 28 and
48. But 41 of those positions were also in lichess-mg, and it still lost
the match.

**Lessons:**
1. **Fixing the recorded mistakes is not playing better.** A suite built
   from one's own games rewards a net that has seen them. Keep the suite
   apart from the training data (`zimua-mistakes-unseen.epd`: 67
   positions) and let match.py decide.
2. **Narrow data can hurt a small net.** A few percent of the set, all from 300
   games, all from Zimua's own opening book, at a different label depth,
   pulled the H=64 net the wrong way. Likely suspects, not yet separated:
   the narrow source and the low-node self-play results in the WDL
   target. (Mixing label depths is less likely: gen1 at depth 9 and gen2
   at depth 11 were already mixed in the v1.10 net.)

### v1.12: third-generation data, depth-11 labels (2026-12-24/25)

gen3 = 8 hours of self-play by the v1.10/v1.11 net (`datagen.py --eval
nnue/zimua.nnue --nodes 2000`, 3 workers), Stockfish-labelled. It was first
labelled at depth 9, then, once the shell history showed gen2 had been
labelled at depth 11 (not 9 as assumed), again at depth 11: ~2.0M
positions. Nets: the #45–46 recipe (H=64, B=8, `--cp-scale 0.75 --wdl
0.1`, warm-started from the v1.11 net, 20 epochs) on gen1 + gen2 + gen3.
Baseline: main.py with `EvalFile=versions/zimua-1.11.nnue`, so only the net
differs.

| # | Date | Candidate | Baseline | Games | Result (W-L-D) | Elo (95% CI) | LOS | Verdict | Action taken |
|---|------|-----------|----------|-------|----------------|--------------|-----|---------|--------------|
| 47 | 2026-12-24 | gen3 labelled at depth 9 (book seed 1) | v1.11 net | 95 (stopped) | 20-45-30 | −94 (−156..−37) | 0% | REGRESSION | relabelled at depth 11 |
| 48 | 2026-12-25 | gen3 labelled at depth 11 (book seed 1) | v1.11 net | 300 | 122-98-80 | +28 (−6..+62) | 95% | GAIN (batch, at the threshold) | confirmation batch |
| 48b | 2026-12-25 | same, batch 2 (book seed 2) (pooled: 600 games, 260-184-156, **+44, CI +20..+69, LOS 100%**) | v1.11 net | 300 | 138-86-76 | +61 (+27..+96) | 100% | pooled GAIN | shipped as **v1.12** |
| 49 | 2026-12-24 | check: dev-tip search code vs frozen v1.10 code, same net, `--nodes 2000` (how datagen searches) | v1.10 | 100 | 46-32-22 | +49 (−11..+112) | 94% | no harm | the v1.11 time-management rewrite did not weaken self-play |

**Reading:** the same gen3 positions are ~140 Elo apart depending on
label depth (#47 vs #48/48b), so label depth was the lever, not the data's
source (#49 rules out the search code that generated it). The gain is a
third larger than the control's single batch (#46: +21), so gen3 adds
something beyond retraining, though #46 was never extended.

**Lessons:**
1. **Label depth matters more than data volume.** Depth-9 labels made a
   1.9M-position generation worth about −90; depth 11 made it worth +44.
   gen1 (3.5M positions, the largest set) is still labelled at depth 9:
   relabelling it at depth 11 is the next data step.
2. **Write the recipe down.** gen2's label depth lived only in the shell
   history, and assuming depth 9 cost a day. nnue/README.md ("Data
   generations so far") now records every generation's exact commands.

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
