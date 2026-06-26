# Update — method evaluation: StratifiedGroupKFold select/test with a per-group confusion matrix

> **Scope:** a new way to compare detection methods (`velocity_weight`, `clf_weight`, `accel_weight`,
> and any combination). It reuses the **balanced `L=50` pattern-blocks and the `StratifiedGroupKFold(10)`
> partition + purge** from [UPDATE_LOGISTIC_REG.md](UPDATE_LOGISTIC_REG.md) to give every group a
> confusion-matrix label, then runs **two parallel select/test flows** differing *only* in the
> config-selection score. Produces, per flow, **a single honest scalar per method** and a **method-overlay
> ROC (TPR vs FP-count)**.
>
> **Splitter — `StratifiedGroupKFold(10)`** (the *same* shared partition as the logistic note, not a
> separate split): stratifying on per-pattern fall-region membership balances the falls across folds, while
> the whole-group property is unchanged from plain `GroupKFold`, so the radius-9 purge + leakage argument
> carry over verbatim. See [UPDATE_LOGISTIC_REG.md](UPDATE_LOGISTIC_REG.md) for the construction.

> **Terminology:** as in the logistic note, a **block** is a contiguous range of **pattern indices**
> (each pattern = frames `[p, p+9]`, one scored unit). Blocks tile every pattern → each is tested once.

## Decision — what should be

**Two parallel flows — identical except the decision-score**
- **Same** blocks, partition, knob grid, and per-fold threshold calibration.
- **Flow A (Accuracy):** per fold, find the config maximizing **Accuracy** on the train folds, apply it
  to the held-out fold, record its cells. After every group has been the test fold once, **report the
  pooled Accuracy.**
- **Flow B (F1):** the same procedure with every "Accuracy" → **F1** → report pooled F1.

**Per-group confusion matrix (full set)**
- **Fall group → TP** iff a detection lands in the **causal** window `[F−lower_bound, F−prediction_gap]`;
  else **FN**. (Detection at/after impact does **not** count — early-prediction stays intact.)
- **Normal `L=50` block → FP** iff **≥1 pattern in the block is flagged**; else **TN**. (Flagged normal =
  **FP**, not FN.)
- **Full set** — every normal block, real ratio (not balanced).

**Selection + test (shared `StratifiedGroupKFold(10)` partition + purge)**
- Per method, per flow, per fold: sweep the method's knobs **and calibrate `anomaly_thr`** on the train
  folds, pick the config maximizing that flow's score; apply to the held-out fold; record cells.
- **Same blocks (`L=50`), partition (`k=10`), and per-fold purge** as the clf OOF (radius 9, normal↔normal
  seams only; fall seams skipped — see logistic note). So a test fold's clf scores are OOF **and** config
  selection never sees a near-duplicate of a test pattern.
- **Pool** the held-out cells across folds (each group tested once) → one OOF confusion matrix → the
  flow's overall score.
- **Output:** a table — rows = methods/combos, columns = {Accuracy-flow score, F1-flow score}.

## How to read the two scores (critical)

- **Accuracy = const + (TP − FP)/N** here (TN is a constant minus FP), so it **ranks methods by
  (TP − FP)** — a 1:1 "missed-fall = false-alarm" trade. With `L=50` the FP unit is **fixed (≈ 5 s
  segment)**, so the trade is at least consistent across methods, but it's still an arbitrary unit and the
  number is **compressed near 100 %** (huge constant TN). Treat the Accuracy column as a *(TP − FP)
  proxy*, **not** a headline figure.
- **F1** ignores TN entirely → honest under the imbalance → **the headline scalar.**
- **Comparing the two rankings is the point** — agreement = robust; disagreement = the method trades FP
  vs missed falls differently.

## ROC overlay (TPR vs FP-count) — one graph per flow

**Two ROC graphs** (Flow A, Flow B), each overlaying **7 curves** — the six methods plus a baseline:

```
1) velocity_weight
2) velocity_weight + accel_weight
3) velocity_weight + clf_weight
4) velocity_weight + clf_weight + accel_weight
5) accel_weight
6) clf_weight
+  drop                       (bare baseline: raw anomaly, no weighting)
```

- **Axes:** `x = FP-count` (per-block false alarms), `y = TPR` (falls caught, causal window). FP-count,
  **not** FPR — `FPR = FP/(FP+TN)` with the huge constant TN compresses the whole curve near 0.
- **Sweep:** the **`anomaly_thr`** only.
- **Frozen knobs:** for each method × flow, the non-threshold knobs are fixed to that flow's **MODE
  shipped config** — decided in the OOF eval flow exactly as **`lofo_ship`** does (the most-frequent
  fold-winner knob-config), then run on **all** samples while the threshold sweeps. (*Decide-in-OOF,
  run-on-all* — the "shipping config" pattern already in the code.)
- **Tie to the table:** that flow's pooled-OOF operating point is **one marker on its own ROC** (at the
  calibrated threshold).

> **Honesty caveat:** the curve is the **shipped config's operating curve on all data** — knobs decided
> with OOF guidance, but the curve itself is in-sample, so it is **mildly optimistic** as a generalization
> estimate. The OOF scalars (the table) stay the headline; the ROC is for **shape / operating-point**
> comparison across methods, not an unbiased TPR/FP number.

## Change from current code

- **New:** per-group confusion-matrix labeler (block-FP + causal-TP) and the two parallel select/test
  flows.
- **Reuses:** `detect_falls(return_scores=True)` for fast threshold sweeps, the `LOFO` knob grids +
  per-fold `anomaly_thr` calibration, the **shared `StratifiedGroupKFold(10)` partition + purge** from the
  logistic note (stratified on fall-region membership → falls balanced per fold; whole-group property
  preserves the radius-9 purge), and the **`lofo_ship` MODE-config selection** + `cal_roc_anomaly`-style
  threshold sweep for the ROC.
- **Adapts** `find_tpfpfn`: keep its causal TP-window match; replace cluster-FP with **block-FP**.

## Tasks

1. **Build eval groups = the clf blocks** (fall-regions atomic, normals in `L=50` blocks) on the shared
   `StratifiedGroupKFold(10)` partition + purge.
2. **Per-group labeler:** fall → TP/FN by the **causal window**; normal block → FP/TN by "≥1 flagged
   pattern."
3. **Per-fold selection (×2 flows):** sweep knobs + calibrate `anomaly_thr` on train folds, pick best by
   **Accuracy** (Flow A) / **F1** (Flow B). Build on the **`lofo_knob_grid` style** (velocity swept
   jointly — clean for standalone `clf_weight`/`accel_weight`).
4. **Pool** held-out cells → OOF confusion matrix → overall Accuracy and F1 per method.
5. **Run for every method + combination**, emit the comparison table.
6. **ROC overlay (×2 flows):** freeze each method's MODE shipped knob-config, sweep `anomaly_thr` on all
   samples, plot **TPR vs FP-count** — 6 methods + bare `drop` per graph.

## Notes / caveats

- **What the pooled score measures:** generalization of the *method + selection procedure* (configs
  differ per fold), **not** a single shipped config (re-selected on all folds for deployment) — same
  honesty stance as the LOFO / `clf_weight` OOF.
- **`L=50` and `k=10` are fixed** (shared with the logistic note) → FP granularity and folds are
  consistent across all methods/flows.
- **Standalone `clf_weight` / `accel_weight` are supported** (verified by static reading: `detect_falls`,
  `lofo_knob_grid`, `_lofo_kwargs`, `_config_grid`, `run_config` all branch on `has_clf`/`has_vw` and
  default missing velocity knobs). They ride **raw-drop candidates** (no velocity extrapolation → less
  early), so they are **not apples-to-apples** with the velocity-based curves. Build on the
  `lofo_knob_grid` style (no velocity pinning); `ensure_selected` would pin a harmless, unused velocity
  factor. *Confirm on Colab (`run_lofo('clf_weight')`) — not runnable locally.*
- **The purge thins only negative (normal) blocks' edges, never falls** (fall-seam purge skipped via the
  `CLF_GUARD` invariant) → no effect on TP/FN, and ≈free.
- **Boundary / nested leakage (second-order):** the detector's backward window (`win_len=10`) can read a
  few signal frames from a neighboring train block; detections are attributed by **decision-frame index**
  → block. `clf_score_history` is OOF via the shared partition; full nested CV deemed overkill.
- **Small N:** ~5 falls per test fold at k=10 (selection uses ~45 train falls); prefer the pooled number
  over per-fold figures. The ~5/fold is **emergent** — `StratifiedGroupKFold` equalizes label-1 *pattern*
  mass per fold; even fall-*event* count follows only because the fall groups are similarly sized — not a
  direct objective.
- **Free diagnostic:** both metrics are computable from each flow's pooled matrix, so the off-diagonal
  (Flow A's F1, Flow B's Accuracy) can be reported to show how far the two selections diverge.
