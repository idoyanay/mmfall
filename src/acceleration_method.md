# Acceleration-based early fall prediction (`method='accel'`)

This document describes the acceleration-based detector added to
`compute_metric_early_predict` in `src/mmpredict.ipynb`. It extends the existing causal
predictor (`method='drop'` / `method='velocity'`) with second-order kinematics. For the
base causal algorithm see [compute_metric_early_predict.md](compute_metric_early_predict.md).

---

## Motivation

The existing detectors react to **position** (`method='drop'`: the centroid has already
dropped) or to **velocity-extrapolated position** (`method='velocity'`:
`estimated_Z = Z + Vz·t`). Both are *lagging* indicators of a fall:

- By the time the centroid has dropped, the fall is well underway.
- Early in a fall the vertical velocity `Vz` is still small, so the velocity model
  under-predicts the drop and fires late — or misses the fall entirely.

In the derivative chain *position ← velocity ← acceleration*, **acceleration is the
leading indicator**: the body accelerates downward *before* velocity builds up and *before*
the height drops. Acceleration is also physically discriminative:

- A real fall approaches **free-fall** (`Az ≈ −9.8 m/s²`) on the way down.
- A fast-but-**controlled** descent (sitting, bending, lying down) decelerates — its
  acceleration stays well below free-fall and turns **positive** as the person slows.

So acceleration lets us (a) detect **earlier**, before impact, and (b) **reject false
alarms** from controlled descents that pure position/velocity cannot separate from falls.

---

## The method

Two ideas, both layered on top of the existing weighted-anomaly machinery.

### #1 — Second-order (constant-acceleration) extrapolation

Replace the constant-velocity extrapolation with a constant-acceleration one:

```
t           = prediction_gap · frame_duration        # frame_duration = 0.1 s
az_used     = clip(Az[end_win], −g_clamp, +g_clamp)  # g_clamp = 9.8 m/s²
estimated_Z = Z[end_win] + Vz[end_win]·t + ½·az_used·t²
drop_ok     = (Z[start_win] − estimated_Z) ≥ centroidZ_thr
```

- During the accelerating phase of a fall, `Az` is strongly negative, so the `½·Az·t²`
  term **enlarges** the predicted drop → the threshold is crossed **earlier** and falls the
  velocity model misses are caught.
- For a decelerating descent, `Az` is **positive**, so the term **raises** `estimated_Z`
  and **shrinks** the predicted drop → false falls are suppressed.
- `Az` is clamped to ±free-fall to bound noise and prevent the quadratic term from blowing
  up over the prediction horizon.

This is a strict generalization of `method='velocity'`: with `Az ≡ 0` it is **identical** to
the velocity method (a clean nested ablation).

### #2 — Acceleration gate

Require a fall-like downward acceleration in the **recent** window near the decision frame:

```
gate_ok = (min Az over [end_win − lower_bound, end_win]) ≤ −accel_thr      # if accel_thr set
```

A detection is emitted only when `drop_ok AND gate_ok`. The gate removes controlled-descent
false positives (their acceleration never approaches free-fall) and, because it is specific,
lets `centroidZ_thr` be loosened for earlier triggering without an FP blow-up. The window is
*recent* (the last `lower_bound + 1` frames) so it corroborates the extrapolation's `Az[end_win]`
with current dynamics rather than stale pre-fall frames. Setting `accel_thr=None` disables the
gate (uses #1 only).

### Guard-rail variant (`method='accel_guard_vel'`)

In practice the 2nd-order term (#1) adds little at `prediction_gap` = 2–3: the centroid decline
during a fall is fairly steady, so `½·Az·t²` barely moves the predicted drop. The guard-rail keeps
the **velocity (1st-order) detector unchanged** and uses acceleration only as a **veto**:

```
estimated_Z = Z[end_win] + Vz[end_win]·t            # identical to method='velocity'
drop_ok     = (Z[start_win] − estimated_Z) ≥ centroidZ_thr
guard_ok    = any( Az[j] < −accel_guard_thr  for j in [end_win − accel_prev_buffer + 1 .. end_win] )
```

A candidate is kept only when `drop_ok AND guard_ok`. The guard window is the last
`accel_prev_buffer` frames **including** the decision frame (default `accel_prev_buffer = 5`); the
threshold is a tunable `accel_guard_thr` (default `2.0`, i.e. `Az < −2`). The intent is to drop the
velocity detector's false-alarm clusters from steady/controlled descents (whose acceleration never
goes sharply negative) while keeping the same true falls — higher precision/F1 at equal recall.
Nesting: if the guard passes at every frame it is identical to `velocity`; if it never passes it
emits nothing.

---

## Estimating acceleration: causal quadratic fit

`Az` is produced by `quadratic_acceleration(centroidZ_history, win=10)` (the notebook uses a 10-frame
window to match the 1 s motion pattern; the helper's default is `win=5`):

- At each frame `i`, fit `Z(τ) = a + b·τ + c·τ²` (τ in frames) by least squares over the
  **backward** window `[i−win+1, i]`, then take `Az = 2c`, converted to m/s² via
  `2c / dt²` with `dt = 0.1`.
- **Causal** (backward-looking only) — valid for an honest predictor.
- The least-squares fit smooths the signal, avoiding the noise amplification of a naive
  second difference. `win` is the single bias/variance knob (shorter = more responsive to a
  sudden onset, noisier; longer = smoother, more lag).
- Frames with fewer than 3 prior samples return `0.0`.

A Kalman-filter estimator (online, measurement-fusing, uncertainty-aware) was considered but
deferred as future work; the quadratic fit is simpler, has one interpretable knob, and needs
no noise-model tuning.

---

## Implementation map (all in `src/mmpredict.ipynb`)

- **`quadratic_acceleration(centroidZ_history, win=5)`** — new helper next to
  `numerical_velocity`. Returns an `Az` history aligned to `centroidZ_history`.
- **`compute_metric_early_predict.detect_falls(...)`** — new `method='accel'` branch and new
  parameters `centroidAz_history`, `accel_thr=None`, `g_clamp=9.8`. The existing `'drop'` /
  `'velocity'` paths are untouched, so all prior callers are unaffected.
- **`detect_falls(..., method='accel_guard_vel', accel_prev_buffer=5, accel_guard_thr=2.0)`** — the
  guard-rail variant: velocity 1st-order extrapolation **plus** the `Az < −accel_guard_thr` veto over
  the last `accel_prev_buffer` frames. Weighted exactly like `velocity`.
- **Weighted anomaly** — the existing weighted-threshold branch now applies to
  `method in ('velocity', 'accel', 'accel_guard_vel')`, reusing the *same* drop-ratio weight. (An
  acceleration-aware *severity* term in the weight is intentionally deferred — see below.)
- **`cal_roc_anomaly` / `cal_roc_centroid`** — forward `centroidAz_history`, `accel_thr`,
  `g_clamp`, `accel_prev_buffer`, `accel_guard_thr` to `detect_falls`.

### Parameters

| Param | Meaning | Default |
|---|---|---|
| `centroidAz_history` | per-frame `Az` (m/s²) from `quadratic_acceleration` | required for `accel`/`accel_guard_vel` |
| `accel_thr` | `accel` gate threshold; `min Az` in the recent window must be ≤ `−accel_thr` | `None` (gate off) |
| `g_clamp` | clamp on `|Az|` used in the extrapolation (free-fall bound) | `9.8` |
| `accel_prev_buffer` | `accel_guard_vel` guard window length (frames, incl. `end_win`) | `5` |
| `accel_guard_thr` | `accel_guard_vel` veto threshold; some frame in the window must have `Az < −accel_guard_thr` | `2.0` |
| `win` | quadratic-fit window length (in `quadratic_acceleration`) | `5` (notebook uses `10`) |

---

## Evaluation (notebook cells)

Comparisons use **F-score-based config selection**. For each method (`drop`, `velocity`, `accel`,
`accel_guard_vel`) we sweep its config grid — `drop`: {`anomaly_thr`, `centroidZ_thr`}; `velocity`: +
{`scale`, `power`}; `accel`: + {`accel_thr`}; `accel_guard_vel`: velocity grid + {`accel_guard_thr`}
(with `accel_prev_buffer`=5 fixed) — score every config by **F1** and **F2** (precision = TP/(TP+FP), recall =
TP/(TP+FN); FP = false-alarm cluster count), and keep the **top-3 per F-metric** (printed for
transparency). Two methods are then compared **top-1 × top-1 per F-metric** in the per-fall TP/FN and FP
disagreement style: the F1 and F2 summaries are printed first, then the plots, each preceded by the full
configs used and the caught/missed (or FP-raised) context. Per-fall plots show, per method, its **base**
(drop) or **effective/weighted** (velocity/accel) anomaly threshold, the **predicted centroidZ**
(velocity 1st-order, accel 2nd-order), the **pattern-window** start/end lines, and an acceleration
overlay. Helpers (`fbeta`, `run_config`, `select_top_configs`, `cfg_label`, `cfg_full_label`,
`effective_anomaly_thr`, `predicted_height`, `plot_compare_fall`, `compare_pair`, `report_tpfn`,
`report_fp`, `print_top3`) and the `TOP_CONFIGS_BY_GAP` dict are defined in cell 31. All cells run at
**gap ∈ [2, 3, 4]** (HVRAE only): every cell loops over the gaps and each gap is selected and compared
**only against itself** (per-gap `TOP_CONFIGS_BY_GAP[gap]`; gap-keyed `config_results_*`), since both the
extrapolation horizon and the TP window depend on the gap.

- **Cells 31 / 32 — drop ↔ velocity** TP/FN and FP disagreement (top-1 × top-1 per F).
- **Cell 33 (A)** — compute `centroidAz_history` (quadratic, `win=10`) and a locally-declared
  `numeric_acceleration` (finite-difference of radar `centroidVz`, `win=10`); plot quadratic vs numeric
  `Az` over 3 falls; select accel's top-3 for **both** Az sources; then compare **accel-quadratic ↔
  accel-numeric** (TP/FN and FP, top-1 × top-1 per F).
- **Cell 34 (B)** — anomaly-threshold ROC (drop / weighted-velocity / accel-#1-only / accel-#1+#2 at
  three gate levels), complementary to the top-config comparisons.
- **Cell 35 (C)** — per-GT-fall classifier (accel-only / mvp-only / both / neither) at each method's
  F1-top-1 config, plus a velocity-vs-accel plot of an **accel-only** fall (skipped, with a note, when
  there is none at that gap).
- **Cell 36 (D)** — MVP-vs-accel demo on an **accel-only** fall at the F1-top-1 configs (skipped when none):
  1st- and 2nd-order predicted heights and the 1st-/2nd-order **effective (weighted) anomaly thresholds**
  (computed inline, illustration only — the detector is unchanged).
- **Cells 37 / 38 (E/F) — accel ↔ velocity** TP/FN and FP disagreement (top-1 × top-1 per F), with
  acceleration overlaid on the plots.
- **Cell 39 (G) — accel_guard_vel ↔ velocity** TP/FN and FP disagreement (top-1 × top-1 per F), per
  gap. The guard grid sweeps `accel_guard_thr ∈ {1,2,3}` (`accel_prev_buffer`=5) on top of velocity's
  grid; the point is to show the guard cutting velocity's false-alarm clusters at equal recall.

---

## Deferred (future work)

- **Acceleration-aware anomaly severity (#3):** make the weighted-anomaly threshold a function
  of acceleration severity (not just the drop ratio). Currently `accel` reuses the velocity
  drop-ratio weight unchanged.
- **Lead-time / earliness metric:** report, per true positive, the number of frames before the
  ground-truth hit-ground frame, to quantify "how early" each method predicts.
- **Kalman-filter `Az` estimator:** online, fuses `centroidZ` + radar `Vz`, provides
  uncertainty — useful for deployment if the quadratic fit's onset lag limits earliness.
