# Plan — implement UPDATE_LOGISTIC_REG.md + UPDATE_EVALUATION.md

## Context

`src/mmpredict.ipynb` detects falls early via a composable token detector; a supervised
`clf_weight` Doppler-onset classifier (Cell 33) feeds a per-frame onset probability into the
threshold weighting. Two design notes were written (untracked) specifying the next iteration:

- **`src/UPDATE_LOGISTIC_REG.md`** — harden the `clf_weight` classifier: (A) widen the onset
  window 0.5 s → 1 s, and (B) balance/leakage-purge the out-of-fold CV by chunking normal
  stretches into fixed `L=50` blocks and switching to a 10-fold grouped CV + per-fold train-side
  purge. (The spec says `GroupKFold(10)`; per Decision 5 below we adopt `StratifiedGroupKFold(10)`.)
- **`src/UPDATE_EVALUATION.md`** — a *new* method-comparison: a per-group confusion-matrix
  select/test that **reuses the very same 10-fold grouped+purge partition** from the logistic
  note, runs **two parallel flows** (select by Accuracy / by F1), reports a pooled-OOF table, and
  draws a 7-curve TPR-vs-FP-count ROC per flow.

The eval update structurally depends on the logistic update (shared partition), so logistic lands
first. Goal: implement both in the notebook (via the `read_and_update_ipynb` skill), keep the LOFO
selector/shipping cells (34–36) intact, **park §26–§28** (the old OOF ΔTPR/Δlead comparison) and make
the confusion-matrix eval the primary comparison, and update the prose docs.

## Decisions locked (from clarifying Q&A)

1. **Eval threshold selection** = maximize the flow's own score (Accuracy for Flow A, F1 for
   Flow B) jointly over **knobs × `anomaly_thr`** on the train folds. **No FP budget** (Accuracy/F1
   already penalize false alarms). The old LOFO `lofo_calibrate` (smallest thr ≤ B) is *not* used here.
2. **Replace §26–§28** — park cells 37–39 with the existing `[PARKED — superseded … ]` convention;
   the new confusion-matrix eval (new cells) is the primary comparison.
3. **Scope** = both updates, logistic first.
4. **Docs** = update `clf_weight.md`, `METHOD_EVOLUTION.md`, `CLAUDE.md`, the two `UPDATE_*.md` specs,
   and add a short doc for the new eval.
5. **Splitter = `StratifiedGroupKFold(10, shuffle=False)`** (user decision) for the **shared** partition
   used by *both* the clf classifier and the eval — replacing plain `GroupKFold`. Stratify on
   fall-region membership so falls are ≈ balanced across folds; it still keeps each group whole-in-fold,
   so the purge + leakage argument are unchanged. The clf's OOF scores shift ⇒ re-check Part A's AUC.

---

## Part A — UPDATE_LOGISTIC_REG (rewrite Cell 33, `src/mmpredict.py:3002-3105`)

### A1. Constants + invariant
- `CLF_LOWER_BOUND = 5 → 10` (onset window `[F−10, F−1]` = 1 s).
- `CLF_K = 5 → 10`.
- New: `CLF_BLOCK_L = 50`, `CLF_BLOCK_MIN = 25`, `CLF_PURGE_RADIUS = 9`.
- Assert the invariant **immediately after constants**, written against the constant so the two can't
  drift: `assert CLF_GUARD >= CLF_LOWER_BOUND + CLF_PURGE_RADIUS` (20 ≥ 10+9 = 19, margin 1) — this is
  what lets us skip the fall↔normal purge.

### A2. Group construction — fall groups atomic, normal stretches split into `L=50` blocks
Replace the single-group-per-run loop (current 3056-3066). Keep `_isfall` (3048-3055) **unchanged**.
For each contiguous run of equal `_isfall`:
- `_isfall==True` (fall region incl. guard, merged): one atomic group (unchanged behavior).
- `_isfall==False` (normal stretch): tile into contiguous `L=50`-pattern blocks; if the trailing
  block is `< CLF_BLOCK_MIN` (25) **and** there is a previous block in this stretch, merge it into the
  previous block. Each block is its own group.

Export per-group metadata (consumed by Part B):
- `clf_groups` (pattern → gid, as today, but now many normal blocks).
- `clf_block_is_normal` (np.bool array, gid → True if a normal block, False if a fall group).
- `normal_pattern_mask = ~_isfall` (pattern → in a normal block).

Sketch:
```python
clf_groups = np.full(clf_N, -1, dtype=int); blk_is_normal = []
gid = 0; i = 0
while i < clf_N:
    j = i
    while j < clf_N and _isfall[j] == _isfall[i]: j += 1
    if _isfall[i]:
        clf_groups[i:j] = gid; blk_is_normal.append(False); gid += 1
    else:
        starts = list(range(i, j, CLF_BLOCK_L))
        if len(starts) >= 2 and (j - starts[-1]) < CLF_BLOCK_MIN: starts.pop()  # merge tail
        for bi, s in enumerate(starts):
            e = starts[bi + 1] if bi + 1 < len(starts) else j
            clf_groups[s:e] = gid; blk_is_normal.append(True); gid += 1
    i = j
clf_block_is_normal = np.array(blk_is_normal, dtype=bool)
assert (clf_groups >= 0).all() and len(clf_block_is_normal) == gid
```
(On DS2 each fall group holds exactly one GT fall — min inter-fall gap is 192 ≫ 2·`CLF_GUARD`=40 — so
the merged-fall case is currently a singleton; the loop handles ≥1 anyway.)

### A3. Shared partition — `StratifiedGroupKFold(10, shuffle=False)` + per-fold train-side purge
`StratifiedGroupKFold` keeps each group **whole-in-fold** (so the leakage guarantee + the purge below
are unchanged from plain `GroupKFold`) **and** balances a class label across folds. We stratify on
per-pattern fall-region membership `y = _isfall.astype(int)` — groups are class-homogeneous (fall groups
all-1, normal blocks all-0), so this distributes the ~50 fall groups ≈ evenly → **~5 falls/fold** (fixes
the "GroupKFold balances patterns, not falls" risk, R1). `shuffle=False` ⇒ deterministic given
`(y, groups)`; built **once** here and reused by Part B (which never re-splits). Vectorize the purge and
export `CLF_FOLDS` + a `fold_of` pattern→fold array:
```python
from sklearn.model_selection import StratifiedGroupKFold
def _purged_folds(groups, normal_mask, strat_y, k=CLF_K, radius=CLF_PURGE_RADIUS):
    folds = []
    skf = StratifiedGroupKFold(n_splits=k, shuffle=False)        # deterministic; balances strat_y
    for tr, te in skf.split(np.arange(len(groups)), strat_y, groups=groups):
        te_norm = np.sort(te[normal_mask[te]])                   # normal-block test patterns
        keep = np.ones(len(tr), bool)
        if len(te_norm):
            trn = normal_mask[tr]                                # which train patterns are normal
            p = tr[trn]                                          # candidate train normals only
            pos = np.searchsorted(te_norm, p)
            dl = np.where(pos > 0,            p - te_norm[np.maximum(pos-1, 0)],           radius+1)
            dr = np.where(pos < len(te_norm), te_norm[np.minimum(pos, len(te_norm)-1)] - p, radius+1)
            keep[np.where(trn)[0][np.minimum(dl, dr) <= radius]] = False   # purge normal↔normal only
        folds.append((tr[keep], te))
    return folds
CLF_FOLDS = _purged_folds(clf_groups, normal_pattern_mask, _isfall.astype(int))
fold_of = np.empty(clf_N, int)
for _f, (_, _te) in enumerate(CLF_FOLDS): fold_of[_te] = _f      # pattern → fold (groups are whole-fold)
```
Fall↔normal seams are skipped automatically (only normal-train candidates, measured to normal-test).
Purge removes only **normal (label-0)** train patterns — positives live in fall groups (`normal_mask`
False) ⇒ never purged. Test sets are the raw splitter test sets ⇒ **coverage preserved** (every pattern
scored once). The whole-group property ⇒ the radius-9 leakage argument (A4) is identical to before.
(Replace Cell 33's `from sklearn.model_selection import GroupKFold` import with `StratifiedGroupKFold`.)

### A4. Scoring loop + leakage unit-check
- Scoring loop unchanged except it iterates `CLF_FOLDS` instead of `GroupKFold(...).split(...)`; `_trl`
  = labeled patterns of the (already purged) train set. Produces `clf_score_history` exactly as before.
- **Unit-check (task 3), assert:** for every fold, **no labeled-train pattern is at distance < 10** from
  any labeled-test pattern. Distance 10 is the *admissible minimum* (radius-9 purge ⇒ surviving
  normal↔normal pairs are ≥ 10 apart = no shared frame; positive↔anything ≥ 11 by the guard/invariant).
  Code the comparator as `violation iff dist < 10` (i.e. `dist <= 9`) — **not** `dist <= 10` — so a
  legitimate exactly-10 pair doesn't trip it. Vectorize per fold (searchsorted, as A3); the assert
  message prints the offending `(train_idx, test_idx, dist)`.

### A5. Diagnostics (3082-3105)
- `_pre`/AUC block already uses `CLF_LOWER_BOUND` ⇒ auto-updates to the 1 s window (task 1 — OOF AUC
  must hold; printed).
- Update the header print to say `StratifiedGroupKFold(10), L=50 blocks + radius-9 purge`.
- Add a **balance** print: patterns/fold (`[len(te) for _,te in CLF_FOLDS]`) to show (B) fixed the old
  ~100× skew, plus `#fall-groups`, `#normal-blocks`.
- **Falls-per-fold check:** print `np.bincount(fold_of[np.array(sorted(int(x) for x in gt_start_falls))],
  minlength=CLF_K)` and `assert` every fold has ≥ 1 fall. With `StratifiedGroupKFold` this should now read
  ~even (≈5/fold) — the print *confirms* the stratification worked (vs plain GroupKFold, which balanced
  patterns not falls).

---

## Part B — UPDATE_EVALUATION (new cells; park §26–§28)

Insert **after Cell 36** (LOFO head-to-head); **park cells 37–39** (§26–§28) with the existing
`[PARKED — superseded by the confusion-matrix evaluation (§29–§31); kept verbatim… ]` comment. Cells
34–36 stay (the new eval reuses a few of their *utilities*). The new eval is **3 cells**:

> **Folding = `StratifiedGroupKFold(10)`, NOT LOFO.** The eval iterates the **10 shared
> StratifiedGroupKFold folds** built in Part A (`CLF_FOLDS`/`fold_of`). Each held-out fold contributes
> **TP/FN** from *its* fall groups (causal window) **and FP/TN from *its* normal `L=50` blocks** (block
> flagged iff ≥1 pattern in it fires) — that is where FP and TN come from. Selection happens on the other
> 9 folds; the chosen `(knob, thr)` is applied to the held-out fold; **pool all 10 held-out folds → one
> OOF confusion matrix per flow** (each group tested exactly once). This is *distinct* from the LOFO cells
> 34–36 (leave out ONE fall under an FP-cluster *budget*; no TN, no confusion matrix). The only things
> reused from those cells are **folding-agnostic utilities** — `lofo_knob_grid` (a knob-grid builder),
> `lofo_scores` (a thin `detect_falls(return_scores=True)` wrapper over the whole series), `aggregate_mode`
> (MODE of per-fold winners); their `lofo_` names are historical and impose no leave-one-fall-out folding.

> **Footgun:** the eval's causal-TP window uses the **detector's** `lower_bound=5`, *not*
> `CLF_LOWER_BOUND=10`. Window = `[F − 5, F − prediction_gap]` with `prediction_gap=2` (shipped gap).

### B1. New cell §29 — eval toolkit
**Group metadata** from the shared partition (reused, not recomputed — use the exported `fold_of`
pattern→fold array from Cell 33; do **not** re-split):
- `allF = sorted(int(x) for x in gt_start_falls)`; fold of fall `F = fold_of[F]` (F is a pattern index
  inside its fall group). On DS2 each fall group holds exactly one F (min inter-fall gap 192 ≫
  2·guard=40), so per-F handling is effectively per-group; code treats each F independently for generality.
- `normal_gids = [g for g if clf_block_is_normal[g]]`; for each, `block_lo[g]=int(idx.min())`,
  `block_hi[g]=int(idx.max())` — **inclusive** last pattern. Fold of block `g = fold_of[block_lo[g]]`
  (all patterns of a group share one fold).

**Roster + constants:** module-level `calc = compute_metric_early_predict(prediction_gap=EVAL_GAP,
lower_bound=EVAL_LB)` (passed to `lofo_scores(cfg, calc)` — two-arg signature, `mmpredict.py:3155`);
`EVAL_GAP=2`, `EVAL_LB=5`, `EVAL_THR_GRID=_THR_GRID` (reuse Cell 34's `np.arange(0,10,0.1)`), and
```python
EVAL_METHODS = ['velocity_weight', 'velocity_weight+accel_weight', 'velocity_weight+clf_weight',
                'velocity_weight+accel_weight+clf_weight', 'accel_weight', 'clf_weight']
EVAL_BASELINE = 'drop'   # bare raw-drop curve on the ROC
```

**Per-knob flag-threshold precompute (the efficiency core).** For a knob config, `lofo_scores(cfg)`
(reuse Cell 34) gives fold/thr-independent `(det, score)` pairs. For each fall F and each normal block
g, precompute the **max score** of detections that would flag it (a fall F is a TP at threshold T iff
`max score over dets in [F−LB, F−GAP] ≥ T`; a block is FP iff `max score over dets in [lo,hi] ≥ T`):
```python
def knob_flag_thr(scored):                       # scored = lofo_scores(cfg): fold/thr-independent
    d = np.array([x[0] for x in scored]); s = np.array([x[1] for x in scored])
    o = np.argsort(d); d, s = d[o], s[o]
    def mx(lo, hi):                              # max score over dets in the INCLUSIVE [lo, hi]
        a = np.searchsorted(d, lo, 'left'); b = np.searchsorted(d, hi, 'right')
        return s[a:b].max() if b > a else -np.inf
    fF = {F: mx(F - EVAL_LB, F - EVAL_GAP) for F in allF}   # matches find_tpfpfn's INCLUSIVE window
    fB = {g: mx(block_lo[g], block_hi[g]) for g in normal_gids}   # block_lo/hi inclusive
    return fF, fB
```
The inclusive `[lo,hi]` window (left-search on `lo`, right-search on `hi`) matches `find_tpfpfn`'s
`window_start <= det <= window_end` (`mmpredict.py:1052-1054`). Then the threshold sweep + fold split
are pure counting on these precomputed thresholds — **no re-running the detector per (thr, fold)**.
Sorted + `searchsorted` vectorizes the whole `EVAL_THR_GRID` at once:
`TP_counts(grid) = nF − np.searchsorted(np.sort(fF_subset), grid, 'left')` — **`side='left'` is
load-bearing** (it computes `#{fF ≥ T}`, matching `detect_falls`' `loss ≥ thr`; `'right'` would give
`#{fF > T}` and silently break the equivalence at ties). Same for `FP_counts`.

**`eval_confusion(fF, fB, F_subset, blk_subset, T)`** → `(TP, FP, FN, TN)` by counting `fF[F] ≥ T`
over `F_subset` (else FN) and `fB[g] ≥ T` over `blk_subset` (else TN). No `gt_predict_frames` immunity
is applied: on DS2 the pre-impact on-ground plateau is shorter than the guard, so normal blocks
effectively never contain an on-ground frame — and if one ever did, a detection there is *correctly* an
FP under block-labeling (which deliberately replaces cluster-FP), so omitting the immunity is right
either way.

**Flow score:** `flow_score('acc', tp,fp,fn,tn) = (tp+tn)/(tp+fp+fn+tn)`;
`flow_score('f1', …) = fbeta(tp,fp,fn,1.0)` (reuse `fbeta`, Cell 31).

**`eval_select_test(method, flow)`** — precompute per knob `(cfg, total_scale, fF, fB)` once over **all**
F/blocks, where `total_scale = cfg.get('scale',0)+cfg.get('scale_accel',0)+cfg.get('scale_clf',0)`
(mirrors `lofo_select`, `mmpredict.py:3190`). **For each of the 10 StratifiedGroupKFold folds** (membership
from `fold_of`): select `(knob, thr)` maximizing the flow score on the **9 train folds'** F's+blocks
(vectorized grid sweep), apply it to the **held-out fold**, and accumulate that fold's cells (TP/FN from
its falls, FP/TN from its blocks). After all 10 folds, **pool** the held-out cells → one OOF confusion
matrix. Tie-break `key=(score, T, −total_scale)` → highest score, then larger thr (more conservative),
then smaller Σscale (simpler). Degenerate fold (0 train falls ⇒ F1≡0 for all knobs, picked by
tie-break) is ruled out by Part A's `falls/fold ≥ 1` assert. Returns
`dict(method, flow, TP, FP, FN, TN, winners=[per-fold knob+thr])`; cache by `(canonical_method, flow)`
so §30/§31 don't recompute, and reuse the same `(fF, fB)` for the ROC.

### B2. New cell §30 — comparison table (two flows + free-diagnostic off-diagonal)
For each method in `EVAL_METHODS + [EVAL_BASELINE]` and each flow ∈ {`acc`,`f1`}: pool the held-out
cells → Accuracy and F1. Print a table: rows = methods, **headline** columns = Flow-A Accuracy and
Flow-B F1; also print the **off-diagonal free diagnostic** (Flow-A's F1, Flow-B's Accuracy) and the raw
TP/FP/FN/TN per flow. Add the doc's "how to read" caption (Accuracy ≈ const + (TP−FP)/N; F1 is the
headline; agreement of the two rankings = robust).

### B3. New cell §31 — ROC overlay (×2 flows, 7 curves + markers)
For each flow, one figure overlaying 7 curves (the 6 `EVAL_METHODS` + bare `drop`):
- **Frozen knobs** = that flow's **MODE** shipped knob-config: `mode_knob, _ = aggregate_mode(winners)`
  (it returns `(mode_knob, votes)`, `mmpredict.py:3302`; reuse Cell 35's
  `aggregate_mode`/`_canon_knob`/`snap_to_grid`/`_KNOB_GRIDS`) over `eval_select_test`'s per-fold winners.
- Sweep `anomaly_thr` over `EVAL_THR_GRID` **on all samples** using the MODE knob's `knob_flag_thr`
  over **all** F/blocks: `TPR(T) = #{F: fF[F]≥T}/len(allF)`, `FP_count(T) = #{g: fB[g]≥T}`. Plot
  `x = FP_count`, `y = TPR`.
- **Marker** = operating point: re-select the MODE knob's `anomaly_thr` on **all** samples by
  maximizing the flow score (mirrors `lofo_ship`'s re-calibrate-on-all step, but with the flow-score
  objective rather than a budget); place a marker at its `(FP_count, TPR)`.
- Honesty caption per the doc (curve is the shipped config's in-sample operating curve; the OOF table is
  the headline).

---

## Part C — Docs

- **`src/clf_weight.md`** — Parameters table `CLF_LOWER_BOUND/CLF_GUARD/CLF_K` → `10 / 20 / 10`;
  onset window `[F−5,F−1]`→`[F−10,F−1]` (1 s); "Groups" + "OOF GroupKFold(5)" paragraphs → describe the
  `L=50` normal blocks, **`StratifiedGroupKFold(10)`** (stratified on fall-region membership), and the
  radius-9 normal↔normal train-side purge + invariant.
- **`src/METHOD_EVOLUTION.md`** §2.5 — `GroupKFold(5)`/0.5 s onset → 1 s onset + `StratifiedGroupKFold(10)`+purge.
- **`CLAUDE.md`** — Code Map `clf_weight classifier cells` bullet (1 s window, k=10, `StratifiedGroupKFold`,
  purge); the `compute_metric_early_predict` bullet / Documentation Map: replace the §26–§28 OOF comparison
  reference with the new confusion-matrix eval; add the new doc to the Documentation Map.
- **`src/UPDATE_LOGISTIC_REG.md` + `src/UPDATE_EVALUATION.md`** — both specs say `GroupKFold(10)`
  throughout; update to `StratifiedGroupKFold(10)` (stratified on fall-region membership, `shuffle=False`)
  with the rationale (balance falls/fold; whole-group property preserves the purge/leakage argument).
- **New `src/confusion_matrix_eval.md`** — concise spec of the block-FP/causal-TP labeler, the two
  flows (Accuracy/F1, maximize-score threshold, no budget), the shared `StratifiedGroupKFold(10)` partition
  reuse, and the ROC. Note `evaluation_protocol.md` (§26–§28) is now superseded for the comparison role.

---

## Files to modify
- **First action (on approval): save this plan to `src/update_clf_and_eval_plan.md`** (user-requested
  in-repo copy of this plan; created before any code changes so it can be reviewed/versioned in the repo).
- `src/mmpredict.ipynb` (via `read_and_update_ipynb` skill only) — Cell 33 rewrite; park cells 37–39;
  insert 3 new cells after Cell 36. Regenerate `src/mmpredict.py` with `nb_to_py.py` after each edit.
- Docs: `src/clf_weight.md`, `src/METHOD_EVOLUTION.md`, `CLAUDE.md`, `src/UPDATE_LOGISTIC_REG.md`,
  `src/UPDATE_EVALUATION.md`; add `src/confusion_matrix_eval.md`.

## Reused existing code (do NOT reinvent)
- `lofo_knob_grid`, `lofo_scores`, `_lofo_kwargs`, `_THR_GRID` — Cell 34 (`mmpredict.py:3124-3158`).
  `lofo_knob_grid` already supports standalone `clf_weight`/`accel_weight` (velocity swept jointly).
- `aggregate_mode`, `_canon_knob`, `snap_to_grid`, `_KNOB_GRIDS` — Cell 35 (`mmpredict.py:3281-3302`).
- `fbeta` — Cell 31 (`mmpredict.py:2501`). `detect_falls(return_scores=True)` / `find_tpfpfn` causal
  window — `mmpredict.py:927,1029`. `StandardScaler`, `LogisticRegression` — Cell 33;
  `StratifiedGroupKFold` (new import, replaces Cell 33's `GroupKFold`).

## Verification
- **Local (numpy-only; venv lacks scipy/sklearn — see memory `notebook-runs-on-colab-only`):**
  1. `python ~/scripts/nb_to_py.py src/mmpredict.ipynb` then `python -m py_compile src/mmpredict.py`.
  2. Standalone numpy stub-test of the **splitter-agnostic** pure logic (no sklearn): block-splitting
     (L=50 tiling + `<25` tail merge); the **purge + leakage assert** fed a hand-made fold list (assert
     surviving normal↔normal distance ≥ 10, positives never purged, coverage = every pattern in exactly
     one test fold); and `eval_confusion`/`knob_flag_thr` on a tiny synthetic `(scored, falls, blocks)`
     (assert it equals a brute-force `detect_falls(threshold=T)` filtering — Cell 34's `return_scores`
     cross-check style). `StratifiedGroupKFold` itself needs sklearn ⇒ exercised on Colab.
- **Colab (full, user-run):** SETUP → Cell 33 — verify the **falls-per-fold print is ≈ even**
  (StratifiedGroupKFold working) and **OOF AUC holds** vs the 0.5 s/k=5 baseline → 34–36 → the 3 new eval
  cells (table + 2 ROC figures). Compare downstream gap=2 TP/FP to the current clf (logistic-note task 6).

## Open risks / notes
- **`StratifiedGroupKFold(10)` is the shared splitter** (adopted, user decision) — it balances falls
  across folds (stratify on `_isfall`) *and* keeps groups whole, so the purge + radius-9 leakage argument
  are unchanged; only the fold *assignment* of whole groups changes. Caveats: (a) it shifts the clf's OOF
  `clf_score_history` vs plain GroupKFold ⇒ re-check Part A's AUC; (b) `shuffle=False` for a reproducible
  shared partition; (c) the A5 falls-per-fold print should now read ≈ even — if not, inspect the
  stratification label. (Deviates from the `UPDATE_*.md` text "GroupKFold(10)"; those docs are updated to
  match — Part C.)
- **Resolved non-issues on DS2** (verified during review, worth a one-line note in the code):
  per-F TP count == `find_tpfpfn`'s greedy 1-TP-per-GT (min inter-fall gap 192 ≫ window/cluster span);
  no merged multi-fall groups; block-FP legitimately differs from cluster-FP (the spec's intended change).
- **Second-order leakage** (a train fold's clf scores were produced by a model that saw the held-out
  fold): accepted per UPDATE_EVALUATION ("clf_score_history is OOF via the shared partition; full
  nested CV deemed overkill"). The first-order guarantee (test-fold clf scores never saw that fold)
  holds via the shared partition.
- **Cost:** the triple's grid is ~1875 knobs; the precompute-then-count design keeps the
  thr×fold sweep cheap, but the per-knob `lofo_scores` + `knob_flag_thr` still scale with grid size.
  Mirror Cell 37's `COMPARE_SKIP` escape hatch (optional skip set) if a session is slow.
- **Standalone `accel_weight`/`clf_weight`** ride raw-drop candidates (no velocity earliness) ⇒ not
  apples-to-apples with the velocity curves; surface this in the table/ROC caption (per the note).
- **`L=50`, `k=10` are fixed** and shared logistic↔eval ⇒ consistent FP granularity and folds.
