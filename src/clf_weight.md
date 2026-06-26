# Supervised Doppler-onset weighting (`clf_weight`)

This document describes the `clf_weight` component token added to the composable detector in
`src/mmpredict.ipynb`, and the supervised classifier that feeds it. For the base causal algorithm
see [compute_metric_early_predict.md](compute_metric_early_predict.md); for the other tokens see
[acceleration_method.md](acceleration_method.md).

---

## Motivation

The other weight tokens lower the effective anomaly threshold from *kinematics* of the centroid
(`velocity_weight`: drop ratio; `accel_weight`: acceleration severity). `clf_weight` adds an
**orthogonal, learned** signal: a per-frame **fall-onset probability** trained on **per-point
Doppler dispersion** — the radial-velocity spread that flailing limbs produce at the start of a
fall (a leading indicator that does not require the centroid to have dropped yet).

It is a **supervised** add-on (it uses DS2 fall labels), which departs from the train-on-normal-only
thesis of the HVRAE — so it is a *complementary* weight, not part of the anomaly model. Because the
candidate generator is unchanged, `clf_weight` improves TPR/FP **within `velocity_weight`'s earliness
horizon**; it does not by itself fire earlier than the velocity candidate gate.

---

## The token

`clf_weight` is a **weight** token (like `accel_weight`): it does not add a candidate term, it
multiplies a factor into the effective-anomaly-threshold weight, **per frame `j`** over the same
backward anomaly window the other weights use:

```
weight   *= 1 + clf_scale · clf_score_history[j] ** clf_power      # clf_score in [0, 1]
eff_thr   = anomaly_thr / weight
```

Composition (parsed by `parse_method()`):

- `method='velocity_weight+clf_weight'` — **the primary form**: velocity Vz-extrapolated candidates +
  effective threshold = `(velocity drop-ratio factor) × (clf factor)`. This is "clf scaling **in
  addition to** velocity's".
- `method='clf_weight'` — standalone: raw-drop candidates + clf factor only ("**instead of**" velocity,
  but note raw-drop candidates lose velocity's earliness).
- **Nested ablation:** `clf_scale=0` ⇒ factor `= 1` ⇒ byte-identical to the same method without
  `clf_weight` (zero-regression; asserted in the smoke test).

`clf_score_history` is a global array (length `N`, aligned to `centroidZ_history`/`HVRAE_loss_history`)
produced by the classifier cell below. Detector params: `clf_score_history`, `clf_scale` (default 0),
`clf_power` (default 1). The toolkit (`run_config`, `_config_grid`, `select_top_configs`, `cfg_label`,
`effective_anomaly_thr`, `ensure_selected`) mirrors `accel_weight`: the velocity factor is pinned to
`velocity_weight`'s per-F-metric best and the clf factor `(clf_scale, clf_power)` is swept on the fine grids.

---

## The classifier (cell `clf_weight_train`)

A tiny, regularized **logistic regression**, trained and evaluated **leakage-free**.

- **Features (3, padding-immune):** per-pattern Doppler dispersion `disp` (mean over the 10 frames of
  the per-frame std of Doppler over the 64 points — the oversampler preserves per-frame variance, so
  this is honest on the cached `(N,10,64,4)` tensor; no `load_bin` change), the onset `slope` (OLS slope
  of per-frame std across the 10 frames), and `centroidVz`.
- **Labels:** `1` on the pre-impact onset window `[F − lower_bound, F − 1]` (on-ground frames excluded);
  `0` on **clean DS2-normal**, defined as **exactly `~_isfall`** — outside *every* fall region (its guard
  band **and** the on-ground extension); the rest (both guard bands + on-ground) is excluded (`−1`).
  Defining `0` as `~_isfall` (not a symmetric `[F−guard, F+guard]`) is **load-bearing for leakage**: it
  keeps every labeled-`0` pattern inside a *normal block*, so the radius-9 normal↔normal purge (below) can
  protect it. Were the right guard band beyond the on-ground plateau labeled `0` instead, those patterns
  would sit *inside a fall group* (unreachable by the purge) one index from the next normal block across the
  group seam — a leak the unit-check catches. Negatives are **DS2-normal only** (domain-matched) — using DS0
  negatives would let the model separate DS0-vs-DS2 recording cues instead of fall-vs-normal.
- **Groups:** every index belongs to exactly one group. **Fall regions are atomic** — each connected
  fall-region (`[F−guard, on-ground-end+guard]`, overlapping ones merged) is one group. **Normal stretches
  between falls are tiled into fixed `L=50`-pattern blocks** (`CLF_BLOCK_L=50`; a trailing block shorter
  than `CLF_BLOCK_MIN=25` merges into the previous block when the stretch already has ≥ 2 blocks), each block
  its own group. Atomic fall groups are what make the split leakage-safe: stride-1 windows overlap 9/10
  frames, so a fall's near-duplicate patterns must stay in one fold; the `L=50` blocks give many similarly
  sized normal groups so the folds balance.
- **Shared OOF `StratifiedGroupKFold(10)`:** one partition (`CLF_K=10`, `shuffle=False`) is built **once**
  in Cell 33 (`CLF_FOLDS`/`fold_of`) and **reused by the confusion-matrix eval** (which never re-splits).
  It is stratified on per-pattern fall-region membership (`_isfall`) — groups are class-homogeneous (fall
  groups all-1, normal blocks all-0), so it balances label-1 **pattern** mass across folds; an even
  fall-**event** count per fold (~5/fold) is an *emergent* consequence of the fall groups being similarly
  sized, not a direct objective. Each group stays whole-in-fold (so the leakage guarantee is unchanged from
  plain `GroupKFold`). Per fold, a **train-side radius-9 purge** (`CLF_PURGE_RADIUS=9`) drops only
  normal-train patterns within 9 of any normal-test pattern — killing the residual normal↔normal
  9-frame-overlap leak while leaving positives (in fall groups) untouched and preserving coverage (every
  pattern scored once). The fall↔normal seam needs no purging by the invariant
  `CLF_GUARD ≥ CLF_LOWER_BOUND + 9` (20 ≥ 19): the guard pushes the previous normal block ≥ 10 patterns
  before the first labeled positive, so no surviving cross-class pair shares a frame. Per fold, fit
  `StandardScaler` + elastic-net `LogisticRegression` (`l1_ratio=0.5, C=1.0, class_weight='balanced',
  solver='saga'`) on the (already-purged) training falls' labeled frames, then `predict_proba` for **all**
  held-out-group indices. Stitching the folds gives a `clf_score_history` in which every value comes from a
  model that never saw that fall. (For deployment you would refit on all labeled data; OOF is for honest
  evaluation.)
- **Prints:** OOF AUC (pre vs vigorous-normal, and vs all-normal), the **train-vs-OOF AUC gap** (overfit
  check — large gap ⇒ over-regularize/drop features), and the standardized coefficients (interpretable;
  a null result is diagnostic).

---

## Evaluation (cell `clf_weight_eval`)

Mirrors the `accel_weight` section: per gap, `velocity_weight` vs `velocity_weight+clf_weight` (top-3
configs, TP/FN and FP disagreement plots), **plus** the earliness evidence:

- **Per-TP lead-time** = `F − (earliest detection in [F−lower_bound, F−prediction_gap])`, in frames.
- **Event-level bootstrap TPR 95% CI** (resample falls with replacement).

---

## Honesty / caveats

- OOF makes the reported TP/FP/lead-time **leakage-free**; selecting the top config on the same OOF
  scores is a *mild* optimism (small grid, few params) — report the comparison, not a cherry-picked point.
- **Earliness is within velocity's horizon** — `clf_weight` reweights the threshold on velocity-generated
  candidates; firing *earlier than the velocity gate* would need a standalone candidate path (deferred).
- The classifier is supervised on ~50 falls; trust the train-vs-OOF gap and event-level CIs over point estimates.

---

## Implementation map (all in `src/mmpredict.ipynb`)

| Piece | Where |
|---|---|
| `clf_weight` token (detector) | `ALLOWED_TOKENS`/`CANONICAL_ORDER` + `detect_falls` weighted block |
| toolkit `clf_weight` branches | `run_config`, `_config_grid`, `select_top_configs`, `cfg_label`/`cfg_full_label`, `effective_anomaly_thr`, `ensure_selected` |
| classifier → `clf_score_history` | cell `clf_weight_train` |
| eval + lead-time + bootstrap CI | cell `clf_weight_eval` |

### Parameters

| Param | Meaning | Default |
|---|---|---|
| `clf_score_history` | per-frame onset probability ∈ [0,1] | required for `clf_weight` |
| `clf_scale` | strength of the clf threshold-weight factor | `0.0` (off ⇒ nested ablation) |
| `clf_power` | exponent on `clf_score` in the factor | `1.0` |
| `CLF_LOWER_BOUND` / `CLF_GUARD` / `CLF_K` | onset-window / group guard band / OOF folds | `10` / `20` / `10` |
