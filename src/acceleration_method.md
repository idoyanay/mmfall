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

---

## Estimating acceleration: causal quadratic fit

`Az` is produced by `quadratic_acceleration(centroidZ_history, win=5)`:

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
- **Weighted anomaly** — the existing weighted-threshold branch now applies to
  `method in ('velocity', 'accel')`, reusing the *same* drop-ratio weight, so `accel` is
  weighted exactly like `velocity`. (An acceleration-aware *severity* term in the weight is
  intentionally deferred — see below.)
- **`cal_roc_anomaly` / `cal_roc_centroid`** — forward `centroidAz_history`, `accel_thr`,
  `g_clamp` to `detect_falls`.

### Parameters

| Param | Meaning | Default |
|---|---|---|
| `centroidAz_history` | per-frame `Az` (m/s²) from `quadratic_acceleration` | required for `accel` |
| `accel_thr` | gate threshold; `min Az` in the recent window must be ≤ `−accel_thr` | `None` (gate off) |
| `g_clamp` | clamp on `|Az|` used in the extrapolation (free-fall bound) | `9.8` |
| `win` | quadratic-fit window length (in `quadratic_acceleration`) | `5` |

---

## Evaluation (notebook cells)

Six analysis cells (gap=2, HVRAE only) were appended:

- **A** — compute `centroidAz_history` and sanity-plot it against `centroidZ` on a known fall
  (the negative-acceleration onset should precede the drop; a positive impact spike follows).
- **B** — anomaly-threshold ROC comparing `drop` / weighted-velocity / accel-#1-only /
  accel-#1+#2 at three gate levels, plus an `accel_thr` sweep defining `ACCEL_THR_LEVELS`
  (`small/medium/large`).
- **C** — per-GT-fall classifier (accel-only / mvp-only / both / neither) with TP/FP/FN.
- **D** — milestone demo: first-detection frame for weighted-velocity vs accel, plus the
  second-order predicted point.
- **E** — per-fall TP/FN disagreement between **9 accel configs** (3 weightings × 3
  `accel_thr`) and a **fixed** weighted-velocity baseline `(scale=3.5, power=1.0)`, with a
  top-5-by-TPR/FP table and `best_thr = argmax(GT falls accel catches that velocity misses)`.
- **F** — false-positive disagreement for the same configs, reusing E's operating points.

---

## Deferred (future work)

- **Acceleration-aware anomaly severity (#3):** make the weighted-anomaly threshold a function
  of acceleration severity (not just the drop ratio). Currently `accel` reuses the velocity
  drop-ratio weight unchanged.
- **Lead-time / earliness metric:** report, per true positive, the number of frames before the
  ground-truth hit-ground frame, to quantify "how early" each method predicts.
- **Kalman-filter `Az` estimator:** online, fuses `centroidZ` + radar `Vz`, provides
  uncertainty — useful for deployment if the quadratic fit's onset lag limits earliness.
