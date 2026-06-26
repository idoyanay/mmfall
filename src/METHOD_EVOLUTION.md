# Method evolution since the MVP (Milestone 3) — review summary

This document traces what the detector has become since the **Milestone 3 demo** (the MVP), in the
order things were added. It is a reading aid for review, not a spec — the authoritative per-feature
docs are [compute_metric_early_predict.md](compute_metric_early_predict.md),
[acceleration_method.md](acceleration_method.md), and [clf_weight.md](clf_weight.md).

**Honesty note on results.** The notebook only runs end-to-end on Colab (local venv lacks
scipy/sklearn), so most A/B numbers below were *not* re-validated after the last refactors. The one
hard, reproduced number is the `velocity_weight` fix (see §2.1). Everywhere else, "results" means the
intended/measured effect at the time the feature landed, flagged when unvalidated.

---

## 1. The base situation — Milestone 3 demo + the `velocity` method

**Last commit that edited the Milestone 3 demo:** `ea0629a` *"enhance Milestone 3 demo with threshold
sweep and weighted-only fall classification"* (2026-04-10). The demo itself was built across three
commits: `3f85f77` (gap=2 ROC + fall classifier + drop-vs-velocity visual), `d846a42` (TP/FP/FN
prints), and `ea0629a` (threshold auto-sweep, weighted-only classification, per-method labeled plot).

The detector at that point was a **fixed `method` string** (`'drop'` or `'velocity'`), not composable
tokens. The velocity method was introduced in `a34eef5` (unweighted) and `f40dacb` (weighted).

### 1.1 Flow of the `velocity` method (the MVP detector)

In `compute_metric_early_predict.detect_falls(loss_history, centroidZ_history, threshold, ...)`:

1. **Causal window.** Slide a **backward-looking 10-frame** window; the decision frame is the window
   *end* (`end_win = i`, `start_win = i − 9`). (Base `compute_metric` used a 20-frame *centered*
   window — post-hoc. The early-predict version made it causal.)
2. **Candidate (centroidZ-drop) test.** Extrapolate the centroid height forward by one prediction
   horizon using the radar-reported vertical velocity:
   ```
   t           = prediction_gap · frame_duration          # frame_duration = 0.1 s
   estimated_Z = centroidZ[end_win] + centroidVz[end_win] · t
   candidate iff  centroidZ[start_win] − estimated_Z ≥ centroidZ_thr        # default 0.6 m
   ```
   (`method='drop'` is the same test with `estimated_Z = centroidZ[end_win]`, no extrapolation.)
   A velocity candidate is stored as a `(end_win, start_win)` tuple.
3. **Anomaly confirmation.** For each candidate, look at a backward anomaly window
   `[end_win − 9 − lower_bound, end_win − 9]` and require the HVRAE reconstruction loss to spike:
   - **Unweighted:** `loss[j] ≥ threshold` for some `j` in the window.
   - **Weighted (`weighted=True`, the `f40dacb` addition):** lower the effective threshold in
     proportion to how far the *predicted* height has dropped from the standing height:
     ```
     Z_ref  = centroidZ[start_win]
     ratio  = max(0, (Z_ref − estimated_Z) / Z_ref)
     weight = 1 + weight_scale · ratio^weight_power
     eff_thr = threshold / weight
     ```
4. **TP/FP/FN.** `find_tpfpfn` clusters raw detections, counts a cluster TP only if it fires in the
   pre-fall window `[gt_first − lower_bound, gt_first − prediction_gap]` (strictly *before* impact),
   uses the DS2_PREDICT fall-region mask so detections *during* a fall aren't penalized as FP, and
   counts unmatched GT falls as FN.

**Motivation.** Pure drop detection only fires *after* the centroid has already fallen. Extrapolating
by `Vz·t` lets the candidate cross the drop threshold a few frames earlier; the weighted anomaly check
makes the model more sensitive exactly when a large drop is predicted.

> **Known latent bug (original to `f40dacb`, fixed much later — see §2.1):** the weighted check
> evaluated `ratio` *per anomaly-frame `j`* using `estimated_Z_j = cz[j] + vz[j]·t`. The whole anomaly
> window lies at/before `Z_ref`'s frame, so `ratio` clamped to ≈0 at the loss spike and the weight was
> ≈1 — i.e. `velocity` weighted ≈ `velocity` *unweighted* for its entire life as the MVP.

---

## 2. The big refactor — from fixed names to composable tokens (`2675861`)

Commit `2675861` replaced the fixed `method` string with a **`+`-joined set of orthogonal component
tokens**, parsed by `parse_method()` / `canonical_method()`. The old names (`'velocity'`, `'accel'`,
`'accel_guard_vel'`, `'accel_weight_thr'`) were **retired** and now raise `ValueError`. Every feature
below is a token that composes freely; `''`/`'none'`/`'drop'` is the bare detector.

Token map (old name → token):

| Old fixed method | Composable token(s) today |
|---|---|
| `'velocity'` (weighted) | `velocity_weight` |
| `'velocity'` (unweighted) | `velocity_weight` with `weight_scale=0` |
| `'accel'` | `accel_extrapolation+accel_gate` |
| `'accel_weight_thr'` | `accel_weight` |
| `'accel_guard_vel'` | **removed** (the gate `accel_gate` is the survivor) |

### 2.1 `velocity_weight` — Vz extrapolation + drop-ratio threshold weight

- **Algorithm.** The candidate term `+ Vz·t` **and** the drop-ratio anomaly weight are coupled into
  one token (there is no standalone unweighted `velocity` token; set `weight_scale=0` for that).
- **Implementation detail / the fix (`a4c74c6`).** The drop-ratio weight was hoisted out of the
  per-`j` loop to a **single per-candidate value** computed from the candidate's own predicted drop at
  `end_win` (mirroring how `accel_weight` already worked). This fixed the §1.1 inert-weight bug.
- **Motivation.** Earlier + more sensitive firing than raw drop.
- **Results (reproduced, the one hard number).** On DS2, `a=0.2, cz=0.5, s=3.5, gap=2`: TP/FP/FN
  **32/4/18 → 42/9/8** after the fix; 7 falls flip miss→TP, `drop` unchanged. Before the fix the
  weighted detector differed from `weight_scale=0` by only ~3 of 360 detections — effectively a no-op
  since birth.

### 2.2 `accel_extrapolation` — second-order (constant-acceleration) candidate term

- **Algorithm.** Adds `½ · clip(Az, ±g_clamp) · t²` to `estimated_Z` (and to the velocity weight's
  `est`, keeping the two consistent). `Az` from the causal quadratic fit (§3).
- **Motivation.** Acceleration is the *leading* indicator in the chain position←velocity←acceleration:
  the body accelerates downward before `Vz` builds and before the height drops, so the threshold is
  crossed earlier. Decelerating (controlled) descents have positive `Az`, which *shrinks* the
  predicted drop and suppresses false alarms.
- **Implementation detail.** Nested: `Az ≡ 0` ⇒ identical to `velocity_weight` (clean ablation).
- **First landed as** `method='accel'` in `0b39b66`/`13ff0da`.

### 2.3 `accel_gate` — free-fall acceleration gate

- **Algorithm.** Emit a candidate only if `min(Az over [end_win − lower_bound, end_win]) ≤ −accel_thr`
  (recent-window check; `accel_thr=None` ⇒ gate off, default later set to 2.0).
- **Motivation.** Controlled descents never approach free-fall, so the gate removes their FPs; because
  it is specific, `centroidZ_thr` can be loosened for earlier triggering without an FP blow-up.
- **History.** Came bundled with `accel_extrapolation` in `method='accel'`; survived the token
  refactor as the standalone gate (it replaced the removed `accel_guard_vel` — see §4).

### 2.4 `accel_weight` — acceleration-severity threshold weight

- **Algorithm.** A second per-candidate threshold factor driven by acceleration severity:
  ```
  az_min = min(Az over [start_win, end_win])
  sev_az = clip(−clip(az_min, −g_clamp, 0)/g_clamp, 0, 1)     # free-fall → 1, non-downward → 0
  weight = (velocity drop-ratio factor) · (1 + az_scale · sev_az^az_power)
  ```
  The factors **multiply**; `az_scale=0` ⇒ reduces to `velocity_weight` (nested, zero-regression).
- **Motivation.** Lower the anomaly bar further only where a predicted drop **and** a downward
  acceleration co-occur — the joint fall signature controlled descents lack.
- **Caveat (documented, important).** The anomaly window *precedes* the drop, so if a fall's free-fall
  `Az` trough doesn't land inside `[start_win, end_win]` the factor stays ≈1 and the method collapses
  to `velocity_weight`. The eval cell prints a per-fall `min(Az)`-over-window diagnostic to check this.
- **First landed as** `method='accel_weight_thr'` in `d351cbe`. **Results: unvalidated** (needs HVRAE
  + DS2 on Colab).

### 2.5 `clf_weight` — supervised Doppler-onset threshold weight (`2675861`)

- **Algorithm.** A **per-frame** factor `1 + clf_scale · clf_score_history[j]^clf_power`, multiplied
  into the effective-threshold weight over the backward anomaly window. `clf_score_history[j]` ∈ [0,1]
  is a learned **fall-onset probability**.
- **The classifier (`clf_weight_train`).** A small elastic-net logistic regression on 3
  padding-immune features — per-pattern **Doppler dispersion** (`disp`), its onset **slope**, and
  `centroidVz`. Trained **leakage-free**: labels `1` on the pre-impact onset window, `0` on clean
  **DS2-normal only** (domain-matched), grouped into events, out-of-fold so every score comes from a
  model that never saw that fall.
- **Hardening (later update — `CLF_LOWER_BOUND` 5→10, `CLF_K` 5→10).** The onset window widened
  `0.5 s → 1 s` (`[F−10, F−1]`); the OOF CV moved from **GroupKFold(5)** to
  **StratifiedGroupKFold(10, shuffle=False)** over `L=50`-pattern **normal blocks** (fall regions stay
  atomic; a trailing block `< 25` patterns merges into the previous) with a **per-fold radius-9
  normal↔normal train-side purge** (`CLF_PURGE_RADIUS=9`). Stratifying on per-pattern fall-region
  membership (`_isfall`) balances the label-1 pattern mass across folds (≈5 falls/fold is an *emergent*
  consequence of similarly-sized fall groups, not a direct objective); the invariant
  `CLF_GUARD ≥ CLF_LOWER_BOUND + CLF_PURGE_RADIUS` (20 ≥ 19) lets the fall↔normal seam skip purging —
  provided `clf_y = 0` is labeled over exactly `~_isfall`, so the right guard band beyond the on-ground
  plateau is excluded (`−1`) rather than mislabeled normal *inside* a fall group (where the purge can't
  reach it, which would otherwise trip the leakage unit-check at the group seam).
  StratifiedGroupKFold still keeps each group whole-in-fold, so the radius-9 leakage argument is
  unchanged. This same partition (`CLF_FOLDS`/`fold_of`, built once in Cell 33) is **reused, never
  re-split**, by the §29–§31 eval.
- **Motivation.** An *orthogonal, learned* signal (radial-velocity spread from flailing limbs) that
  doesn't require the centroid to have dropped. It is a **supervised** add-on (uses DS2 labels), so it
  departs from the train-on-normal-only HVRAE thesis — a *complementary* weight, not part of the
  anomaly model.
- **Honesty / limits.** Improves TPR/FP only **within `velocity_weight`'s earliness horizon** (it
  reweights velocity-generated candidates; it does not add a candidate path that fires earlier).
  `clf_scale=0` is a nested ablation identical to the method without it.
- **Results: unvalidated** on real DS2 (sklearn + full sweep run on Colab).

> Note: an earlier per-point **Doppler-*dispersion*** onset hypothesis was **refuted** (variance
> *collapses* at a fall, doesn't spike). The validated orthogonal onset signal is the
> Doppler-*energy* burst (`motion_energy_change` / `highvel_frac_max`) — not yet wired into the
> detector. See the project memory; don't re-propose dispersion.

---

## 3. Acceleration estimator — `quadratic_acceleration`

`Az` (m/s²) is a **causal backward quadratic fit**: at each frame fit `Z(τ)=a+bτ+cτ²` by least squares
over `[i−win+1, i]` and take `Az = 2c / dt²` (`dt=0.1`, notebook uses `win=10`). Backward-looking
(honest predictor), least-squares smoothing avoids second-difference noise, single bias/variance knob
`win`, returns `0.0` with <3 prior samples. A Kalman estimator was considered and **deferred**.

---

## 4. Removed / intermediate methods (dead ends, for context)

- **`accel_guard_vel`** (`34bc6e0`) — a velocity detector + an `Az < −accel_guard_thr` veto over the
  last `accel_prev_buffer` frames. **Removed** in the token refactor; `accel_gate` is the surviving,
  cleaner acceleration filter. The `weighted=` flag and `accel_prev_buffer`/`accel_guard_thr` guard
  params were also dropped — weighting is now driven purely by token presence.

---

## 5. Evaluation infrastructure (evolved alongside the methods)

The *how-we-measure* changed as much as the detector:

1. **`fdab649` — F-score config selection.** Per method, sweep a config grid, score every config by
   **F1 and F2**, keep top-3 per F-metric, compare two methods **top-1 × top-1**. Shared toolkit
   (`run_config`, `select_top_configs`, `plot_compare_fall`, `compare_pair`, …); per-gap `[2,3,4]`.
2. **`44e4b9b` — decoupled sections.** Each analysis section runs standalone after a one-time SETUP via
   `ensure_selected(method, gap)` (selects + caches top configs); no section reads another's results.
3. **`f056b8e` — LOFO + lead-time + evaluation protocol.** Leave-one-fall-out OOF config selection
   under an absolute FP-cluster budget with per-fold threshold calibration; OOF-TPR + Wilson CI as the
   honest headline; `lead_time_for_fall` (per-TP earliness, frames before impact);
   `detect_falls(return_scores=True)` for single-pass threshold sweeps; weight knobs simplified to
   **linear** (`1 + scale·sev`, dropping `*_power`; `az_scale→scale_accel`, `clf_scale→scale_clf`).
   New doc `evaluation_protocol.md`.
4. **`335723a` — out-of-fold two-metric comparison (§26–§28).** Replaces in-sample F1/F2
   single-point ranking with two co-primary OOF, CI-based metrics: **Metric 1** paired ΔTPR bootstrap
   CI; **Metric 2** paired Wilcoxon / bootstrap median-Δlead CI; a 3×3 dominance/trade-off verdict.
   §27 single-method OOF headline table; §28 grouped pairwise comparisons. The old F1/F2 cells are
   *parked* (commented, moved to the end).

> §26–§28 are now themselves *parked/superseded*: a later update replaced this OOF two-metric
> comparison with the **confusion-matrix evaluation (§29–§31)** — block-FP / causal-TP labeling over
> the shared StratifiedGroupKFold(10) partition, two flows (Accuracy / F1), pooled OOF confusion
> matrices, and a 7-curve TPR-vs-FP-count ROC.

**The earliness metric** (per-TP frames before the GT hit-ground frame) was deferred through the accel
work and is now implemented (`lead_time_for_fall` + LOFO lead reporting).

---

## 6. Results status — what's actually been measured

| Feature | Concrete result | Status |
|---|---|---|
| `velocity_weight` fix (`a4c74c6`) | gap=2 `a=0.2,cz=0.5,s=3.5`: 32/4/18 → **42/9/8** TP/FP/FN | **Reproduced** (cached DS2 loss) |
| `accel_extrapolation`+`accel_gate` | intended: earlier firing + FP suppression | Unvalidated end-to-end |
| `accel_weight` | intended: lower bar on joint drop+free-fall signature | Unvalidated; may collapse to velocity (see §2.4 caveat) |
| `clf_weight` | leakage-free OOF AUC, lead-time, bootstrap CIs | Cells run on Colab; **real-DS2 numbers not yet produced** |
| §26–§28 OOF two-metric comparison | ΔTPR + Δlead CIs, dominance verdict | **Not yet run** (Colab; local venv lacks scipy/sklearn) |

**Bottom line.** The detector grew from a single `velocity` (Vz-extrapolation + drop-ratio weight)
method into a composable token algebra: a candidate generator (`velocity_weight` ⊕ `accel_extrapolation`,
gated by `accel_gate`) and a multiplicative effective-threshold weight (drop-ratio × accel-severity ×
learned Doppler-onset). The MVP's headline bug (inert velocity weight) was found and fixed; the
acceleration and clf tokens are implemented and nested-ablatable but their on-DS2 payoff is still
pending a Colab run under the new OOF/CI protocol.
