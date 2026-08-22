# Acceleration tokens: `accel_extrapolation`, `accel_gate`, `accel_weight`

This document describes the acceleration components of the **composable detector** in
`src/mmpredict.ipynb`. A detection "method" is a `+`-joined set of component tokens parsed once by
`parse_method()` — see [compute_metric_early_predict.md](compute_metric_early_predict.md) for the
base causal algorithm and the token overview. The base detector (no tokens / `drop`) is a raw
centroidZ drop with a binary anomaly check; `velocity_weight` adds a `Vz·t` candidate term **and** a
drop-ratio anomaly weight. The three acceleration tokens layer second-order kinematics on top and
compose freely with `velocity_weight`.

> **STATUS (verified against the notebook).** `ALLOWED_TOKENS = {'velocity_weight', 'accel_weight',
> 'clf_weight'}` and `parse_method()` raises on anything else, so **`accel_extrapolation` and
> `accel_gate` are unreachable**: they were built, are still in the source for reference, and were
> never scored by any reported result. Everything this document says about them describes code that
> cannot execute unless they are re-added to `ALLOWED_TOKENS`. Also note `quadratic_acceleration`
> defaults to `win=3` — three samples for three parameters, so the fit is *exact* (a second
> difference), not a smoothing least squares.

---

## Motivation

The position/velocity detectors react to **position** (`drop`: the centroid has already dropped) or
to **velocity-extrapolated position** (`velocity_weight`: `estimated_Z = Z + Vz·t`). Both are
*lagging* indicators of a fall:

- By the time the centroid has dropped, the fall is well underway.
- Early in a fall the vertical velocity `Vz` is still small, so the velocity model under-predicts the
  drop and fires late — or misses the fall entirely.

In the derivative chain *position ← velocity ← acceleration*, **acceleration is the leading
indicator**: the body accelerates downward *before* velocity builds up and *before* the height drops.
Acceleration is also physically discriminative:

- A real fall approaches **free-fall** (`Az ≈ −9.8 m/s²`) on the way down.
- A fast-but-**controlled** descent (sitting, bending, lying down) decelerates — its acceleration
  stays well below free-fall and turns **positive** as the person slows.

So acceleration lets us (a) detect **earlier**, before impact, and (b) **reject false alarms** from
controlled descents that pure position/velocity cannot separate from falls.

---

## The candidate and threshold pipeline

A candidate fires when the predicted drop clears the threshold **and** the gate (if present) passes:

```
t           = prediction_gap · frame_duration                 # frame_duration = 0.1 s
clip(x)     = clip(x, −g_clamp, +g_clamp)                      # g_clamp = 9.8 m/s²
estimated_Z = Z[end_win]
              + Vz[end_win]·t                                  # if velocity_weight
              + 0.5 · clip(Az[end_win]) · t²                   # if accel_extrapolation
candidate   iff  Z[start_win] − estimated_Z ≥ centroidZ_thr
            and  ( no accel_gate  OR  min(Az over [end_win−lower_bound, end_win]) ≤ −accel_thr )
```

If a weight token (`velocity_weight` or `accel_weight`) is present the anomaly threshold is divided by
the **product** of the active weight factors. The `velocity_weight` and `accel_weight` factors are each a
**single value per candidate** (constant over the backward anomaly window); only the `clf_weight` factor
varies per frame `j`. Otherwise a binary `loss[j] ≥ anomaly_thr` check is used.

### `accel_extrapolation` — second-order (constant-acceleration) term

Adds the `½·clip(Az)·t²` term to the predicted drop:

- During the accelerating phase of a fall, `Az` is strongly negative, so the term **enlarges** the
  predicted drop → the threshold is crossed **earlier** and falls the velocity model misses are caught.
- For a decelerating descent, `Az` is **positive**, so the term **raises** `estimated_Z` and **shrinks**
  the predicted drop → false falls are suppressed.
- `Az` is clamped to ±free-fall to bound noise and keep the quadratic term from blowing up over the
  prediction horizon.
- **Nested:** with `Az ≡ 0` the candidate is identical to `velocity_weight` alone (a clean ablation).
- The same `½·clip(Az[end_win])·t²` term is added to the `velocity_weight` **ratio's** `est`, so the
  weight's notion of "predicted drop" matches the candidate's (consistent first/second-order behavior).

### `accel_gate` — free-fall gate

Require a fall-like downward acceleration in the **recent** window near the decision frame:

```
gate_ok = min(Az over [end_win − lower_bound, end_win]) ≤ −accel_thr      # accel_thr=None ⇒ gate off
```

A candidate is emitted only when `drop_ok AND gate_ok`. The gate removes controlled-descent false
positives (their acceleration never approaches free-fall) and, because it is specific, lets
`centroidZ_thr` be loosened for earlier triggering without an FP blow-up. The window is *recent* (the
last `lower_bound + 1` frames) so it corroborates the extrapolation's `Az[end_win]` with current
dynamics rather than stale pre-fall frames. Setting `accel_thr=None` disables the gate.

### `accel_weight` — acceleration-severity threshold weight

Use acceleration to **dynamically lower the anomaly threshold**, the same way `velocity_weight` does
but driven by acceleration severity. The effective threshold is the **product** of the velocity
drop-ratio weight and an acceleration-severity weight:

```
az_min  = min( Az[j]  for j in [start_win .. end_win] )        # strongest downward Az over the detection pattern
sev_az  = clip( −clip(az_min, −g_clamp, 0) / g_clamp , 0, 1 )  # free-fall → 1, any non-downward Az → 0
weight  = (1 + weight_scale·ratio^weight_power) · (1 + az_scale·sev_az^az_power)
eff_thr = anomaly_thr / weight                                 # one value per candidate; loss[j] checked at every j
```

- `Az` enters as a **single value per detection** — `min Az` over the detection pattern
  `[start_win, end_win]` — and `sev_az` does not vary over the per-`j` loop.
- `az_scale = 0` (or no downward `Az`) → accel factor = 1 → reduces to the `velocity_weight` factor
  (nested, zero-regression). When a fall approaches free-fall (`az_min ≈ −g`) the bar is lowered
  further only where a predicted drop **and** a downward acceleration co-occur — the joint fall
  signature controlled descents lack.
- **Caveat:** the anomaly window precedes the drop, so if a fall's free-fall `Az` trough does not land
  inside `[start_win, end_win]` the accel factor stays ≈1 and the method collapses to `velocity_weight`.
  The `velocity_weight+accel_weight` evaluation cell prints a per-fall `min(Az)`-over-window diagnostic
  to check this empirically before trusting the F1/F2 A/B.

> The old `accel_guard_vel` guard-rail (a velocity detector + an `Az < −accel_guard_thr` veto over the
> last `accel_prev_buffer` frames) was removed in the move to composable tokens; `accel_gate` is the
> surviving acceleration filter.

---

## Estimating acceleration: causal quadratic fit

`Az` is produced by `quadratic_acceleration(centroidZ_history, win=10)` (the notebook uses a 10-frame
window to match the 1 s motion pattern; the helper's default is `win=5`):

- At each frame `i`, fit `Z(τ) = a + b·τ + c·τ²` (τ in frames) by least squares over the **backward**
  window `[i−win+1, i]`, then take `Az = 2c`, converted to m/s² via `2c / dt²` with `dt = 0.1`.
- **Causal** (backward-looking only) — valid for an honest predictor.
- The least-squares fit smooths the signal, avoiding the noise amplification of a naive second
  difference. `win` is the single bias/variance knob (shorter = more responsive to a sudden onset,
  noisier; longer = smoother, more lag).
- Frames with fewer than 3 prior samples return `0.0`.

A Kalman-filter estimator (online, measurement-fusing, uncertainty-aware) was considered but deferred
as future work; the quadratic fit is simpler, has one interpretable knob, and needs no noise-model
tuning.

---

## Implementation map (all in `src/mmpredict.ipynb`)

- **`parse_method(method)` / `canonical_method(method)`** — module-level helpers next to
  `quadratic_acceleration`. `parse_method` splits a `+`-joined string into the active token set and
  raises on unknown tokens; `canonical_method` returns the order-independent string used as cache key
  and label.
- **`compute_metric_early_predict.detect_falls(...)`** — one unified pipeline parses the method and
  conditionally applies each component. Parameters: `centroidVz_history` (required for
  `velocity_weight`), `centroidAz_history` (required for any accel token), `weight_scale`,
  `weight_power`, `accel_thr`, `g_clamp`, `az_scale`, `az_power`. The old `weighted` flag and the
  `accel_prev_buffer` / `accel_guard_thr` guard parameters were removed.
- **Weighted anomaly** — the velocity drop-ratio factor (gated by `velocity_weight`, with the accel
  term folded into its `est_j` when `accel_extrapolation` is active) and the acceleration-severity
  factor (gated by `accel_weight`) multiply into a single per-frame weight.
- **`cal_roc_anomaly` / `cal_roc_centroid`** — forward `method`, `centroidVz_history`,
  `centroidAz_history`, `weight_scale`, `weight_power`, `accel_thr`, `g_clamp`, `az_scale`, `az_power`.

### Parameters

| Param | Meaning | Default |
|---|---|---|
| `centroidVz_history` | per-frame `Vz` (m/s); required for `velocity_weight` | — |
| `centroidAz_history` | per-frame `Az` (m/s²) from `quadratic_acceleration`; required for any accel token | — |
| `weight_scale` / `weight_power` | `velocity_weight` drop-ratio factor `1 + scale·ratio^power` (`scale=0` ⇒ unweighted) | `1.0` / `1.0` |
| `accel_thr` | `accel_gate` threshold; `min Az` in the recent window must be ≤ `−accel_thr` (`None` ⇒ gate off) | `None` |
| `g_clamp` | clamp on `|Az|` (free-fall bound) used in the extrapolation and severity | `9.8` |
| `az_scale` / `az_power` | `accel_weight` factor `1 + az_scale·sev_az^az_power` (`az_scale=0` ⇒ velocity weight) | `0.0` / `1.0` |
| `win` | quadratic-fit window length (in `quadratic_acceleration`) | `5` (notebook uses `10`) |

---

## Evaluation (notebook cells)

Comparisons use **F-score-based config selection**. For each method (a token string) the toolkit
sweeps a config grid — `drop`: {`anomaly_thr`, `centroidZ_thr`}; `velocity_weight`: + {`scale`,
`power`} (fine grid); `velocity_weight+accel_extrapolation+accel_gate`: + {`scale`, `power`,
`accel_thr`} (coarse grid, `accel_thr ∈ {None, 2, 4, 6}`); `velocity_weight+accel_weight`: + {`az_scale`,
`az_power`} (fine grid) with the velocity factor **fixed** to `velocity_weight`'s per-F-metric best —
scores every config by **F1** and **F2** (precision = TP/(TP+FP), recall = TP/(TP+FN); FP = false-alarm
cluster count), keeps the **top-3 per F-metric**, and compares two methods **top-1 × top-1 per F-metric**
in the per-fall TP/FN and FP-disagreement style. Per-fall plots show, per method, its base (drop) or
effective/weighted anomaly threshold, the predicted centroidZ (candidate `estimated_Z`), the
pattern-window start/end lines, and an acceleration overlay. Helpers (`fbeta`, `run_config`,
`select_top_configs`, `cfg_label`, `cfg_full_label`, `effective_anomaly_thr`, `predicted_height`,
`plot_compare_fall`, `compare_pair`, `report_tpfn`, `report_fp`, `print_top3`, `ensure_selected`) and
the `TOP_CONFIGS_BY_GAP` cache (keyed by `canonical_method`) live in the comparison-toolkit cell. All
comparison cells run at **gap ∈ [2, 3, 4]** (HVRAE only), each gap selected and compared only against
itself.

- **drop ↔ velocity_weight** — TP/FN and FP disagreement (top-1 × top-1 per F).
- **accel — quadratic-Az vs numeric-Az** — compute `centroidAz_history` (quadratic, `win=10`) and a
  finite-difference `numeric_acceleration`; plot both over 3 falls; select the
  `velocity_weight+accel_extrapolation+accel_gate` top-3 for each `Az` source and compare them.
- **accel ROC sweep** — anomaly-threshold ROC (drop / weighted `velocity_weight` / accel `#1`-only /
  accel `#1+#2` at three gate levels).
- **classifier** — per-GT-fall outcome (accel-only / velocity-only / both / neither) at each method's
  F1-top-1 config.
- **MVP vs accel demo** — `velocity_weight` (1st-order) vs `velocity_weight+accel_extrapolation+accel_gate`
  (2nd-order) on an accel-only fall: predicted heights and effective (weighted) thresholds (illustration).
- **accel ↔ velocity_weight** — TP/FN and FP disagreement (top-1 × top-1 per F), with acceleration overlaid.
- **velocity_weight+accel_weight ↔ velocity_weight** — TP/FN and FP disagreement (top-1 × top-1 per F),
  per gap; the accel factor is swept while the velocity factor is fixed to `velocity_weight`'s best.
  Includes a per-fall `min(Az)`-over-window diagnostic (does the free-fall trough land inside the
  weight's reach?).

---

## Deferred (future work)

- **Lead-time / earliness metric:** report, per true positive, the number of frames before the
  ground-truth hit-ground frame, to quantify "how early" each method predicts.
- **Kalman-filter `Az` estimator:** online, fuses `centroidZ` + radar `Vz`, provides uncertainty —
  useful for deployment if the quadratic fit's onset lag limits earliness.
