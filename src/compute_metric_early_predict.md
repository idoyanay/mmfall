# `compute_metric_early_predict`: causal prediction algorithm adapted from `compute_metric`

The base algorithm (`compute_metric`) uses a symmetric +-10-frame window around each GT fall for both centroidZ drop detection and anomaly spike matching, making it a post-hoc detector. `compute_metric_early_predict` adapts this into a causal, predictive algorithm with the following key differences.

---

## Detection (`detect_falls`)

- Uses a **backward-looking 10-frame window** (not centered) so detections are causal
- Anomaly spike must occur in a window **before** the centroidZ drop, offset by a configurable `prediction_gap` -- rewarding models that fire early

| Aspect | `compute_metric` (base) | `compute_metric_early_predict` |
|---|---|---|
| CentroidZ window | 20 frames, centered (symmetric) | 10 frames, backward-looking (causal) |
| Detected frame index | Middle of the 20-frame window | End of the 10-frame window |
| Anomaly check window | +-10 around the cluster midpoint | Backward from centroidZ window start, size = `lower_bound` |
| Clustering | Done in `detect_falls` before anomaly check; midpoint is the representative | Done in `find_tpfpfn` after all detection; raw detections passed through |
| TP matching | Detection-first: for each detection, find first matching GT | Cluster-first: for each cluster, find first matching GT |
| TP matching window | `gt +- 10` (symmetric) | `[gt_first - lower_bound, gt_first - prediction_gap]` (asymmetric, pre-fall only) |

---

## Ground truth pre-processing (new cells)

The raw GT annotations mark approximate fall times. Three derived datasets are computed:

- **DS2_START_FALLS**: locates the actual "body hits ground" frame per GT fall by scoring candidates on backward centroidZ drop rate minus forward change, replacing the raw GT annotation frames with precise hit-ground frames
- **DS2_PREDICT**: expands each GT fall into the full set of frames where the person is on the ground (centroidZ < threshold), used for FP filtering
- **DS2_PREDICT_FIRSTS**: the first frame of each expanded fall region

---

## TP/FP/FN classification (`find_tpfpfn`)

Clusters raw detections within 20-frame windows (same as base), then classifies:

- **TP**: a cluster has detections in `[gt_first - lower_bound, gt_first - prediction_gap]` (causal window before the fall, not symmetric around it). That GT fall is consumed (1 TP per GT).
- **FP**: a non-TP cluster where **none** of its frames overlap any GT fall region (`gt_predict_frames` from DS2_PREDICT). Clusters that overlap a real fall but weren't early enough are ignored -- not penalized as FP. When `gt_predict_frames` is `None`, all non-TP clusters are FP (legacy behavior).
- **FN**: GT falls with no matching cluster (same as base).

The key fix vs. the previous version: FP previously used a narrow time window and didn't use DS2_PREDICT at all, causing detections during real falls to be misclassified as FP and FP counts to wobble non-monotonically as threshold increased.

---

## Composable detection tokens

A "method" is no longer a fixed name but a `+`-joined set of orthogonal **component tokens**, parsed once by `parse_method()` (unknown tokens raise `ValueError` — old names like `'velocity'`/`'accel'` are intentionally rejected; `canonical_method()` returns the order-independent string used for labels and caches). Bare `''` / `'none'` / `'drop'` is the base detector (raw centroidZ drop + binary anomaly). The tokens and their full algebra (candidate terms, gate, weights) are documented in [acceleration_method.md](acceleration_method.md); the weighted-anomaly piece that originated here is summarized below.

## Weighted anomaly detection (`velocity_weight` / `accel_weight`)

The `velocity_weight` token does double duty: it extrapolates the candidate (`estimated_Z += Vz·t`) **and** reduces the effective anomaly threshold in proportion to how far the estimated centroidZ has dropped from the person's standing height at the start of the detection window:

```
Z_ref = centroidZ_history[start_win]
est   = centroidZ_history[end_win] + centroidVz_history[end_win] * prediction_gap * frame_duration
        (+ 0.5 * clip(Az[end_win], ±g_clamp) * t**2   if accel_extrapolation is also present)
ratio = max(0, (Z_ref - est) / Z_ref)
weight = 1 + weight_scale * ratio^weight_power               # ONE value per candidate
effective_threshold = anomaly_thr / weight                   # applied to every frame j in the backward window
```

- The weight is computed **once per candidate** from the candidate's own predicted drop (`est` at the
  decision frame `end_win`, the same `estimated_Z` the candidate test uses) and is **constant over the
  backward anomaly window** `[end_win - lower_bound, end_win]` -- it is *not* recomputed per frame `j`. (Up
  to commit `2675861` the ratio was evaluated per `j` with `est_j` at frames *before* `Z_ref`'s frame, so it
  collapsed to ≈1 at the anomaly spike and the velocity weight was effectively inert; this fixes that.)
- `Z_ref` is per-window (not a global constant) -- it's the height before each potential fall began
- `weight_scale` (default 1.0): controls maximum extra weight; `weight_scale=0` makes `velocity_weight` an *unweighted* velocity-extrapolated detector (weight ≡ 1, binary anomaly check)
- `weight_power` (default 1.0): 1 = linear, 2 = quadratic relationship between drop ratio and weight
- the `accel_weight` token multiplies in a second factor `1 + az_scale * sev_az^az_power` (severity from `min Az` over the detection pattern); the two factors multiply when both tokens are present -- see [acceleration_method.md](acceleration_method.md)
- with no weight token present (e.g. bare `drop`, or `accel_extrapolation` / `accel_gate` alone), the original binary anomaly check is used

---

## ROC evaluation

- `cal_roc_anomaly` sweeps anomaly threshold (fixed `centroidZ_thr=0.6`)
- `cal_roc_centroid` sweeps centroidZ threshold (fixed `anomaly_thr=5`)
- Both accept `gt_predict_frames` for proper FP filtering
- Both forward `method`, `weight_scale`, `weight_power`, `accel_thr`, `g_clamp`, `az_scale`, `az_power` to `detect_falls` (the old `weighted` flag and the `accel_prev_buffer` / `accel_guard_thr` guard parameters were removed; weighting is driven purely by token presence)
- Plots: TPR-vs-FP ROC, TP-vs-FP count, TPR-vs-threshold, FP-vs-threshold

---

## Debug/visualization cells

- Per-GT-fall centroidZ + causally-aligned anomaly overlay plots
- HVRAE-vs-HVRAE_SL missed/caught fall analysis
- FP cluster analysis for each model independently
- Weighted velocity ROC: compares drop, unweighted radar, and weighted radar with various (power, scale) configs
- Weighted centroid sweep: centroid threshold sweep comparing unweighted vs weighted radar
