# Confusion-matrix evaluation (block-FP + causal-TP, two flows)

This document describes the per-group confusion-matrix method comparison implemented in
`src/mmpredict.ipynb` cells **§29** (toolkit), **§30** (table), and **§31** (ROC). It reuses the shared
out-of-fold partition from the `clf_weight` classifier (Cell 33). For that partition and the classifier
see [clf_weight.md](clf_weight.md); for the base causal detector see
[compute_metric_early_predict.md](compute_metric_early_predict.md).

---

## What it produces

For each detection method it reports **one pooled out-of-fold (OOF) confusion matrix per flow** — i.e.
`(TP, FP, FN, TN)` aggregated over all 10 held-out folds — and derives Accuracy and F1 from it (§30),
then overlays a TPR-vs-FP-count ROC per flow (§31). Unlike the LOFO cells (34–36, leave-one-fall-out
under an FP-cluster *budget*, which produce no TN and no confusion matrix), this evaluator labels
**normal regions explicitly**, so it has a true-negative count and honest accuracy/F1.

---

## Per-group labeler

The shared partition (Cell 33) splits every pattern into groups: each fall region is one **atomic fall
group**; each normal stretch is tiled into fixed `L=50`-pattern **blocks** (`CLF_BLOCK_L=50`; a trailing
block `< CLF_BLOCK_MIN=25` merges into the previous one). The labeler scores groups, not frames:

- **Fall group → TP / FN.** A fall is a **TP** iff a detection lands in the **causal window**
  `[F − lower_bound, F − prediction_gap]`, else **FN**. The window is inclusive on both ends, matching
  `find_tpfpfn`'s `window_start <= det <= window_end` (`mmpredict.py:1052-1054`).
  > **Footgun:** this window uses the **detector's** `lower_bound=5` (`EVAL_LB`) and
  > `prediction_gap=2` (`EVAL_GAP`) — **NOT** `CLF_LOWER_BOUND=10`. The clf's 1 s onset window and the
  > detector's TP window are different objects; do not conflate them.
- **Normal `L=50` block → FP / TN.** A block is an **FP** iff **≥ 1 of its patterns fires** (any
  detection inside the block's inclusive `[block_lo, block_hi]`), else **TN**. This block-FP rule
  **deliberately replaces** `find_tpfpfn`'s cluster-FP: it gives a fixed, fold-balanced FP granularity
  and a well-defined TN count. No `gt_predict_frames` on-ground immunity is applied — on DS2 the
  pre-impact on-ground plateau is shorter than `CLF_GUARD`, so a normal block never contains an
  on-ground frame, and a detection in a normal block is correctly an FP under block-labeling anyway.

---

## Two parallel flows

Two flows run over the **same** folds and differ **only** in the per-fold selection score:

- **Flow A** selects each fold's config by maximizing **Accuracy**.
- **Flow B** selects by maximizing **F1**.

In both flows, for each of the 10 folds the selection sweeps the **knobs and `anomaly_thr` jointly** on
the **9 train folds** (there is **no FP budget** — Accuracy/F1 already penalize false alarms), applies
the chosen `(knob, thr)` to the **held-out fold**, and pools all 10 held-out folds into one OOF
confusion matrix. Tie-break is `(score, thr, −Σscale)`: highest score, then larger threshold (more
conservative), then smaller total scale (simpler config). `Σscale = scale + scale_accel + scale_clf`.

---

## Shared partition reuse (leakage stance)

The evaluator iterates the **same `StratifiedGroupKFold(10, shuffle=False)` partition** (with the
per-fold train-side radius-9 normal↔normal purge) built **once** in Cell 33 — it reads the exported
`CLF_FOLDS` / `fold_of` and **never re-splits**. Two consequences:

1. A held-out fold's `clf_score_history` values are **OOF** (produced by a model that never saw that
   fold), so the `clf_weight` method is not scored on leaked classifier output.
2. Config selection on the 9 train folds never sees a near-duplicate (stride-1 overlapping) pattern of
   a held-out pattern — the whole-group property plus the radius-9 purge guarantee it.

The stratification balances label-1 **pattern** mass per fold; the roughly even fall-**event** count
(~5/fold) is an **emergent** consequence of fall groups being similarly sized, not a direct objective.
This is **distinct** from the LOFO cells (34–36): leave-one-fall-out, FP-budget calibration, no TN, no
confusion matrix. The only things reused from those cells are folding-agnostic utilities
(`lofo_knob_grid`, `lofo_scores`, `aggregate_mode`); their `lofo_` names are historical.

---

## How to read the two scores

- **Accuracy** ≈ `const + (TP − FP)/N`: TN is a near-constant huge term that compresses Accuracy near
  100%, so the Accuracy column is a **(TP − FP) proxy**, not a headline.
- **F1** ignores TN, so it is **honest under the class imbalance** → **the headline scalar**.
- **Ranking agreement** between Flow A (by Accuracy) and Flow B (by F1) signals a **robust** method;
  disagreement means the method trades false alarms vs missed falls differently. §30 also prints the
  **off-diagonal free diagnostic** (Flow A's F1 and Flow B's Accuracy) from the same pooled matrices.

---

## Efficiency core

The cost is the detector pass per knob (the triple's grid is ~1875 knobs), so the sweep is restructured
to run that pass **once** per knob and make everything else pure counting:

1. **Per-knob flag-threshold precompute** — `knob_flag_thr(scored)` turns a knob's fold/threshold-
   independent `(det, score)` list (`lofo_scores(cfg, calc_eval)`) into per-fall and per-block **max
   scores**: a fall is a TP at `T` iff its window-max score `≥ T`; a block is an FP iff its block-max
   score `≥ T`. These maxes are **fold- and threshold-independent**.
2. **Threshold sweep = counting** — `cells_over_grid` computes the whole `EVAL_THR_GRID` confusion
   matrix via `n − searchsorted(sort(flags), grid, side='left')`. **`side='left'` is load-bearing**: it
   counts `#{flag ≥ T}`, matching `detect_falls`' `loss ≥ thr`; `'right'` would count `#{flag > T}` and
   silently diverge at ties.
3. **Flow-independent caching** — the per-knob precompute is cached per `canonical_method`
   (`_EVAL_KNOB_CACHE`), so Flow A and Flow B share **one** detector sweep; results are cached per
   `(canonical_method, flow)` in `EVAL_CACHE` so §30/§31 don't recompute.

---

## ROC overlay (§31)

Two figures (one per flow), each overlaying **7 curves**: the 6 `EVAL_METHODS` plus the bare `drop`
baseline. For each method:

- **Non-threshold knobs are frozen** to that flow's **MODE** shipped config —
  `aggregate_mode(winners)` over the per-fold winners ("decide-in-OOF, run-on-all").
- The MODE knob is **swept over `anomaly_thr` on ALL falls/blocks**, plotting **x = FP-count**
  (per-block false alarms, **NOT** FPR — the huge constant TN would compress FPR near 0) and
  **y = TPR**.
- A **marker** sits at the operating point: the MODE knob's `anomaly_thr` re-selected on **all** samples
  by maximizing the flow score (mirrors `lofo_ship`'s re-calibrate-on-all, with the flow-score
  objective instead of a budget).

> **Honesty:** the ROC curve is the **shipped config's in-sample operating curve** (knobs decided with
> OOF guidance, but the curve itself is drawn on all data ⇒ mildly optimistic). The **§30 OOF table is
> the headline**; the ROC is for shape / operating-point comparison.

---

## Caveats

- **Standalone `accel_weight` / `clf_weight`** ride **raw-drop** candidates (no velocity extrapolation
  ⇒ no velocity earliness), so they are **not apples-to-apples** with the `velocity_weight` curves;
  surfaced in the §30 table and §31 ROC captions.
- **Second-order leakage** is accepted: a train fold's clf scores came from a model that did see the
  held-out fold. The **first-order** OOF guarantee (a test fold's own clf scores never saw that fold)
  holds via the shared partition; full nested CV was deemed overkill.
- **Block-FP deliberately replaces** `find_tpfpfn`'s cluster-FP — a design choice, not a bug.

---

## Supersedes

The `evaluation_protocol.md` §26–§28 OOF two-metric comparison (ΔTPR / Δlead) is now **superseded for
the method-comparison role** by §29–§31 (cells 40–… are parked). The LOFO selector/shipping cells
(34–36) and the earliness/lead-time machinery remain in force.

---

## Implementation map (all in `src/mmpredict.ipynb`)

| Piece | Where |
|---|---|
| shared partition (`CLF_FOLDS` / `fold_of`) | Cell 33 (`mmpredict.py:3094-3124`) — see clf_weight.md |
| group metadata, `knob_flag_thr`, `cells_over_grid`, `flow_score[_grid]`, `eval_confusion`, `eval_select_test`, caches | §29 (Cell 37, `mmpredict.py:3504-3682`) |
| two-flow comparison table + "how to read" | §30 (Cell 38) |
| TPR-vs-FP-count ROC overlay (×2 flows, 7 curves + markers) | §31 (Cell 39) |
| reused utilities (`lofo_knob_grid`, `lofo_scores`, `aggregate_mode`, `fbeta`) | Cells 31/34/35 |

### Constants

| Param | Meaning | Default |
|---|---|---|
| `EVAL_GAP` | prediction_gap (frames) — shipped LOFO gap | `2` |
| `EVAL_LB` | detector lower_bound; causal-TP window `[F−EVAL_LB, F−EVAL_GAP]` | `5` |
| `EVAL_THR_GRID` | anomaly_thr sweep (reuses `_THR_GRID = np.arange(0,10,0.1)`) | — |
| `EVAL_METHODS` | 6 compared methods | velocity / +accel_weight / +clf_weight / +both / accel_weight / clf_weight |
| `EVAL_BASELINE` | bare raw-drop ROC curve | `'drop'` |
| `CLF_BLOCK_L` / `CLF_BLOCK_MIN` | normal-block size / merge threshold (from Cell 33) | `50` / `25` |
