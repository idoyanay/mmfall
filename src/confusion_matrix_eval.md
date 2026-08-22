# Confusion-matrix evaluation (block-FP + causal-TP, two flows)

This document describes the per-group confusion-matrix method comparison implemented in
`src/mmpredict.ipynb` cells **§29** (toolkit), **§30** (table), and **§31** (ROC), plus the
**fixed-operating-point variant** in **§32** (table) and **§33** (ROC). It reuses the shared
out-of-fold partition from the `clf_weight` classifier (Cell 33). For that partition and the classifier
see [clf_weight.md](clf_weight.md); for the base causal detector see
[compute_metric_early_predict.md](compute_metric_early_predict.md).

> **STATUS (verified against the notebook).** The **§29–§31 flow described below is superseded and
> uncalled**: nothing invokes `eval_select_test`, `_select_policy` or `_boot_se`, and no reported
> output reads `EVAL_PARSIMONY` / `EVAL_SEED` / `EVAL_BOOT`. The **reported** protocol is the
> fixed-operating-point one: both thresholds are pinned (`anomaly_thr = 0.2` for every method;
> `centroidZ_thr = 0.5` for `velocity_weight` methods, `0.4` otherwise), only the weight knobs are
> selected out of fold, ties fall to grid order (= all weights off), and the whole selection is run
> twice — by Accuracy and by F1 — over eight methods, via `eval_select_test_fixed`. There is no
> parsimony policy, no bootstrap and no Wilson interval in the reported path. The parsimony sections
> below are kept as a record of how the protocol got here.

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
confusion matrix.

### Selection key + parsimony policies

The selection key is **`(score, parsimony, threshold)`** — parsimony comes **before** the threshold.
This ordering matters because **Accuracy is near-degenerate** here (a huge constant TN ⇒ scores cluster
in a tiny band), so a vast number of configs **tie** on the train score and the tie-break does almost
all the work. (The earlier key buried parsimony *last*, after threshold, so it never fired — richer
grids overfit the train folds and a method could score **below its own submethod**.)

Because "simplest" can be defined several ways, §29 runs **four parsimony policies in parallel** and
§30/§31 report all four:

| Policy | Rule (config-complexity, smaller = simpler) |
|---|---|
| `n_active` | fewest **active weight channels** (`scale>0` / `scale_accel>0` / `scale_clf>0`), then total scale, then nonlinearity — collapses a richer method to its submethod on score-ties |
| `total_scale` | smallest **summed weight** (`scale + scale_accel + scale_clf`) first, then channel-count, then nonlinearity |
| `none` | **no parsimony** (key = `(score, threshold)`) — the control, ≈ the pre-parsimony behavior |
| `tol_1se` | the **simplest** config (`n_active` flavor) within **one bootstrap standard error** of the best train score — the only policy that can beat a config whose train win is **strict** (not a tie) |

Complexity axes are `scale`, `scale_accel`, `scale_clf`, and **`power`** (`vel_power`); `centroidZ_thr`
is an **operating-point** knob (like `anomaly_thr`) and is deliberately **not** a parsimony axis. `power`
is folded in as a *tertiary* axis `nonlin = power − 1` that counts **only when velocity is active**
(`scale > 0`); when `scale = 0` the velocity term is off and `power` is inert, so a `scale=0` winner has
its `power` **canonicalized to 1.0** at store time (so behaviorally-identical configs don't split §31's
MODE vote). The conservative threshold (largest `T` achieving the knob's best score) is the final
tie-break in every policy.

The **`tol_1se` band** is a **bootstrap SE** of the best config's train score: resample the train falls
and train blocks **independently, with replacement** (`B=1000`, seeded per `(method, flow, fold)`),
recompute the score at the config's **fixed** selected threshold from the precomputed flag-thresholds
(no detector re-run), `SE = std`. It is **metric-agnostic** — so the band is correctly **tiny for the
near-degenerate Accuracy** (Flow A ⇒ `tol_1se ≈ none`) and **meaningful for F1** (Flow B).

> **No policy *guarantees* monotonicity.** The `ε=0` policies (`n_active`, `total_scale`) only fix
> *ties*; `tol_1se` additionally fights *strict* train-wins but still selects each method independently,
> so a richer method can still land below a nested submethod. The four policies are **biases** against
> the overfit; the §30 monotonicity check is the **instrument that scores them**. The only construction
> that would *guarantee* nested monotonicity is hierarchical nested-model selection (out of scope here).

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

## How to read the scores

§30 prints **one table per parsimony policy**. Per flow it reports:

- **Accuracy** ≈ `const + (TP − FP)/N`: TN is a near-constant huge term that compresses Accuracy near
  100%, so the Accuracy column is a **(TP − FP) proxy**, not a headline.
- **F1** ignores TN, so it is **honest under the class imbalance** → **the headline scalar**.
- **Recall = caught / `nF`** ("caught/50") with a **95% Wilson CI** (`_wilson(TP, nF)`, the project's
  OOF catch-rate convention) — the explicit "did we catch the fall" axis, CI-bounded, separate from F1.
- **Ranking agreement** between Flow A (by Accuracy) and Flow B (by F1) signals a **robust** method;
  disagreement means the method trades false alarms vs missed falls differently. The **off-diagonal free
  diagnostic** (Flow A's F1, Flow B's Accuracy) comes from the same pooled matrices.

**Monotonicity check.** After each policy's table, §30 flags every **nested** pair (`sub`'s tokens ⊂
`super`'s, both containing `velocity_weight`) where the super-method's OOF headline (Accuracy for Flow A,
F1 for Flow B) is **below** the sub-method's, printing the **signed gap**. Standalone
`accel_weight`/`clf_weight`/`drop` ride raw-drop candidates (not nested under velocity) and are excluded.
A violation = residual selection overfit; compare which policy has the fewest/smallest violations.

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
3. **Flow- and policy-independent caching** — the per-knob precompute (one detector sweep per knob) is
   cached per `canonical_method` (`_EVAL_KNOB_CACHE`), and the per-fold per-knob train scores are cached
   per `(canonical_method, flow)` (`_EVAL_SUMM_CACHE` via `_eval_fold_summaries`). So **all** flows and
   **all four** parsimony policies share **one** detector sweep and **one** train-score sweep — the four
   policies are cheap O(knobs) reductions. Final results are cached per `(canonical_method, flow, policy)`
   in `EVAL_CACHE`.

---

## ROC overlay (§31)

**Eight figures** — one per `(policy, flow)` pair (4 parsimony policies × 2 flows) — each overlaying
**7 curves**: the 6 `EVAL_METHODS` plus the bare `drop` baseline. For each method:

- **Non-threshold knobs are frozen** to that `(flow, policy)`'s **MODE** shipped config —
  `aggregate_mode(winners)` over the per-fold winners ("decide-in-OOF, run-on-all"). Winners are
  power-canonicalized in §29, so `scale=0` methods have a stable mode.
- The MODE knob is **swept over `anomaly_thr` on ALL falls/blocks**, plotting **x = FP-count**
  (per-block false alarms, **NOT** FPR — the huge constant TN would compress FPR near 0) and
  **y = TPR**. The **x-axis is capped at FP-count ≤ 15** to zoom into the operating region.
- A **marker** sits at the operating point: the MODE knob's `anomaly_thr` re-selected on **all** samples
  by maximizing the flow score.

> **Honesty:** the ROC curve is the **shipped config's in-sample operating curve** (knobs decided with
> OOF guidance, but the curve itself is drawn on all data ⇒ mildly optimistic). The **§30 OOF tables are
> the headline**; the ROC is for shape / operating-point comparison. The **`none`-policy** ROC reproduces
> the pre-parsimony §31 (a built-in regression check).

---

## Fixed-operating-point variant (§32 table, §33 ROC)

§30/§31 **sweep** both thresholds (`centroidZ_thr` over the knob grid and `anomaly_thr` over
`EVAL_THR_GRID`). §32/§33 answer a different question — *at one fixed operating point, how do the methods
compare on Accuracy, and what do their ROC curves look like?* — by **pinning** both thresholds and letting
only the weight knobs vary:

- **`anomaly_thr` = 0.6** for every method (pinned to the `EVAL_THR_GRID` value at index `_FIXED_OP_IDX`,
  so §33's marker lands on exactly the threshold §32 scored at).
- **`centroidZ_thr` = 0.5** for methods that include `velocity_weight`, **0.4** for those that don't
  (`_fixed_cz`).
- Only the **weight knobs** (`scale`/`power`, `scale_accel`, `scale_clf`) are still OOF-selected, **by
  train Accuracy**, over the **same** `StratifiedGroupKFold(10)` folds (`EVAL_FOLDS`): decide on the 9
  train folds, apply the winner to the held-out fold **at the same pinned `anomaly_thr`**, pool the 10
  held-out folds into one OOF confusion matrix.

**§32 table.** One table **per parsimony policy** (all four), with **only** the `A:Acc` column and the
`A TP/FP/FN/TN` cells (single Accuracy flow — no F1, no Recall/CI). The method set is the §30 set **plus
`clf_weight+accel_weight`** (canonical `accel_weight+clf_weight`) plus the bare `drop` baseline. The
Accuracy-axis monotonicity check runs as in §30 (the non-velocity standalones — `accel_weight`,
`clf_weight`, `clf_weight+accel_weight`, `drop` — ride raw-drop candidates and are excluded). Per-method
winners are cached in **`EVAL_FIXED_CACHE`** (keyed by `(canonical_method, policy)`) for §33.

**§33 ROC.** The §31 ROC for this regime: **four figures** (one per policy, Accuracy flow only), each
overlaying the 8 methods. Per method the non-threshold knobs are frozen to §32's **MODE** shipped config
(`aggregate_mode` over the per-fold winners), then `anomaly_thr` is swept on **all** falls/blocks for the
curve shape — but the **operating-point marker is the pinned `anomaly_thr=0.6`**, not the
score-maximizing threshold. Reuses §31's `_pauc`/`_fmt_knob`/`_FPMAX`/`_eval_cmap` and prints the frozen
configs the same way; data comes from §32's `EVAL_FIXED_CACHE`.

**Why it's cheap / correct.** `centroidZ_thr` is baked into the candidate set inside
`lofo_scores`/`detect_falls`, so pinning it = **filtering** §29's cached `_eval_per_knob` list to the
configs whose `centroidZ_thr` matches the pin — the 6 `EVAL_METHODS` reuse §30's cache for free, only
`clf_weight+accel_weight` runs a fresh detector grid. `anomaly_thr` is **not** in the knob dict; the §29
score contract (`score ≥ T` ⟺ `detect_falls(threshold=T)`) means pinning it = scoring at a single
`T=0.6` via the existing `eval_confusion`/`cells_over_grid`. The four policies and the OOF folds are the
**same** machinery as §30 — §32 only restricts the knob set and freezes the threshold.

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
| shared partition (`CLF_FOLDS` / `fold_of`) | Cell 33 — see clf_weight.md |
| group metadata, `knob_flag_thr`, `cells_over_grid`, `flow_score[_grid]`, `eval_confusion` | §29 (Cell 37) |
| parsimony (`_parsimony_axes`/`_parsimony_tuple`/`_canon_inert`), `_eval_per_knob`, `_eval_fold_summaries`, `_boot_se`, `eval_select_test(method, flow, policy)`, caches | §29 (Cell 37) |
| four-policy comparison tables + Recall/Wilson CI + monotonicity check | §30 (Cell 38) |
| TPR-vs-FP-count ROC overlay (4 policies × 2 flows = 8 figures, FP ≤ 15) | §31 (Cell 39) |
| fixed-threshold Accuracy table (`eval_select_test_fixed`, `_fixed_per_knob_acc`, `_fixed_cz`, `EVAL_FIXED_CACHE`) | §32 (Cell 40) |
| fixed-threshold ROC (4 policies, Accuracy flow; marker pinned at `anomaly_thr=0.6`) | §33 (Cell 41) |
| reused utilities (`lofo_knob_grid`, `lofo_scores`, `aggregate_mode`, `fbeta`, `_wilson`) | Cells 31/34/35 |

### Constants

| Param | Meaning | Default |
|---|---|---|
| `EVAL_GAP` | prediction_gap (frames) — shipped LOFO gap | `2` |
| `EVAL_LB` | detector lower_bound; causal-TP window `[F−EVAL_LB, F−EVAL_GAP]` | `5` |
| `EVAL_THR_GRID` | anomaly_thr sweep (reuses `_THR_GRID = np.arange(0,10,0.1)`) | — |
| `EVAL_METHODS` | 6 compared methods | velocity / +accel_weight / +clf_weight / +both / accel_weight / clf_weight |
| `EVAL_BASELINE` | bare raw-drop ROC curve | `'drop'` |
| `EVAL_PARSIMONY` | config-selection tie-break policies (all reported) | `['n_active','total_scale','none','tol_1se']` |
| `EVAL_SEED` / `EVAL_BOOT` | bootstrap RNG seed / replicates (for `tol_1se`) | `0` / `1000` |
| `CLF_BLOCK_L` / `CLF_BLOCK_MIN` | normal-block size / merge threshold (from Cell 33) | `50` / `25` |
| `EVAL_FIXED_THR` | §32/§33 pinned `anomaly_thr` (= `EVAL_THR_GRID[_FIXED_OP_IDX]`) | `0.6` |
| `_fixed_cz(method)` | §32/§33 pinned `centroidZ_thr`: `0.5` if `velocity_weight` else `0.4` | `0.5` / `0.4` |
| `EVAL_FIXED_METHODS` | §32/§33 method set (`EVAL_METHODS` + `clf_weight+accel_weight`) | — |
