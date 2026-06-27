# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

mmPredict extends the [mmFall](https://github.com/radar-lab/mmfall) project from post-hoc fall detection to early fall prediction using a 4D mmWave radar (Texas Instruments AWR1843BOOST) and a Hybrid Variational RNN AutoEncoder (HVRAE). The system is trained exclusively on normal Activities of Daily Living (ADL), then detects falls as anomalies at inference time — a semi-supervised approach requiring no fall data for training. Our additions are causal/predictive evaluation (`compute_metric_early_predict`) and a **composable detector** whose behavior is assembled from `+`-joined component tokens (`velocity_weight`, `accel_extrapolation`, `accel_gate`, `accel_weight`, and a supervised `clf_weight`) rather than a fixed method name — covering velocity-extrapolated candidates, drop-ratio / acceleration-severity / learned-onset anomaly weighting, second-order extrapolation, and an acceleration gate.

The notebook `src/mmpredict.ipynb` is the primary reference for results. The base paper is at https://arxiv.org/abs/2003.02386.

## Documentation Map

This file stays intentionally lean — for full detail, read these instead of duplicating their content here:

- **[README.md](README.md)** — project summary, model table, datasets, and the mmPredict additions (causal evaluation, velocity extrapolation, weighted anomaly detection) with their formulas.
- **[src/compute_metric_early_predict.md](src/compute_metric_early_predict.md)** — the causal/predictive evaluation algorithm in full: detection window, TP/FP/FN matching, weighted anomaly detection, and ground-truth preprocessing.
- **[src/acceleration_method.md](src/acceleration_method.md)** — the acceleration tokens (`accel_extrapolation`, `accel_gate`, `accel_weight`): motivation, second-order extrapolation, the acceleration gate/weight, and the causal quadratic `Az` estimator.
- **[src/clf_weight.md](src/clf_weight.md)** — the supervised `clf_weight` token: the per-point-Doppler fall-onset classifier (leakage-free OOF StratifiedGroupKFold), how it scales the anomaly threshold, and the lead-time/bootstrap evaluation.
- **[src/confusion_matrix_eval.md](src/confusion_matrix_eval.md)** — the primary method comparison: block-FP / causal-TP confusion-matrix eval over the shared StratifiedGroupKFold(10) partition, two flows (Accuracy / F1) and the TPR-vs-FP-count ROC, plus a fixed-operating-point Accuracy table + ROC (cells §29–§33).
- **[src/MODELS_REVIEW.md](src/MODELS_REVIEW.md)** — HVRAE vs HVRAE_SL vs RAE: architectures, loss functions, and code-level differences.
- **[COLAB_GUIDE.md](COLAB_GUIDE.md)** — running the notebook on Google Colab (Drive mount, Keras-2 compatibility, `project_path`).
- **[data/README.md](data/README.md)** — dataset descriptions and the ROS visualization workflow.

## Environment Setup

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
pip install tensorflow keras    # not in requirements.txt; install manually
```

The `venv/` uses Python 3.13. `requirements.txt` only pins data/plotting dependencies (numpy, matplotlib, h5py, etc.) — TensorFlow/Keras must be installed separately.

## Running the Code

The main entry point is the Jupyter notebook:
```bash
jupyter notebook src/mmpredict.ipynb
```

Utility scripts at the project root are run directly:
```bash
# Combine multiple .npy dataset files + their .csv ground truth timesheets into one
python combine.py --filedir data/DS2/

# Visualize raw radar point cloud or processed features (3D animated)
python data_visualizer.py --gtfile <raw.npy> --binfile <processed.npy>

# Inspect processed vs predicted data point-by-point
python data_analyzer.py --test <test.npy> --prediction <pred.npy> --raw <raw.npy>
```

## Code Map

All model and metric code lives in `src/mmpredict.ipynb`; `src/mmpredict.py` is a generated mirror (see Notebook Editing below). Key objects:

- **`data_preproc.load_bin()`** — raw radar `.npy` → motion patterns of shape `(N, 10, 64, 4)`. Raw frames carry 15 fields each (`frame_id, point_id, target_id, centroidX/Y/Z, centroidVx/Vy/Vz, range, azimuth, elevation, Doppler, SNR, noise`). It groups frames into overlapping 10-frame windows (1 s @ 10 fps), applies a 10° tilt-correction rotation + 1.8 m height offset to reach ground coordinates, rotates the centroid velocity too (recording `centroidVz_history`), extracts `(delta_x, delta_y, z, Doppler)` per point (x/y centroid-relative, z absolute), and oversamples each frame to exactly 64 points. With `fortrain=False` it returns `(patterns, centroidZ_his, centroidVz_his)`. Training data is cached as `data/normal_{train,test}_data.npy` (DS0, 80/20 split).
- **`autoencoder_mdl`** — the three models (HVRAE / HVRAE_SL / RAE), all input shape `(10, 64, 4)`, Adam `lr=0.001`, 5 epochs, batch 8, no shuffle. At inference each is rebuilt via `_build_*_architecture()` then filled with `load_weights()` from `saved_model/*.h5`. Architectures and losses: see MODELS_REVIEW.md.
- **`compute_metric`** — base post-hoc detector: centered 20-frame window, symmetric ±10-frame TP matching.
- **`compute_metric_early_predict(prediction_gap, lower_bound=5)`** — our causal predictor. A detection **method is a `+`-joined set of composable component tokens**, not a fixed name — parsed once by `parse_method()` (unknown tokens raise; `canonical_method()` gives the order-independent key used for labels/caches). `detect_falls(..., method='velocity_weight+accel_extrapolation+accel_gate+accel_weight', centroidVz_history=..., centroidAz_history=..., weight_scale=, weight_power=, accel_thr=, g_clamp=9.8, az_scale=, az_power=)`. Tokens: bare `''`/`'none'`/`'drop'` = raw centroidZ drop + binary anomaly check; `velocity_weight` = candidate extrapolated by `Vz·t` **and** the anomaly threshold weighted by the drop ratio (the two are coupled — there is no standalone `velocity` token); `accel_extrapolation` = candidate (and the drop-ratio's estimate) gains a `½·clip(Az)·t²` term; `accel_gate` = candidate filter (`min Az ≤ −accel_thr` over the recent window; `accel_thr=None` ⇒ off); `accel_weight` = the anomaly threshold is *also* weighted by acceleration severity (`min Az`, g-normalized); `clf_weight` = the threshold is weighted by a supervised per-frame fall-onset probability `clf_score_history[j]` learned from per-point Doppler dispersion (see clf_weight.md). Weighting is driven purely by token presence (the old `weighted=` flag and the `accel_guard_vel`/`accel_prev_buffer`/`accel_guard_thr` guard-rail were removed). `find_tpfpfn(..., gt_predict_frames=...)`, `cal_roc_anomaly` (sweeps anomaly threshold, fixed centroidZ=0.6), `cal_roc_centroid` (sweeps centroidZ threshold, fixed anomaly=5). Base causal algorithm: see compute_metric_early_predict.md; token algebra: see acceleration_method.md. The **primary method comparison** is the confusion-matrix eval (cells §29–§31, `eval_select_test`): block-FP / causal-TP labeling over the shared `StratifiedGroupKFold(10)` partition, two parallel flows (select per fold by Accuracy / by F1) × **four parsimony policies** (`n_active`/`total_scale`/`none`/`tol_1se`) for the config-selection tie-break (key = `(score, parsimony, threshold)`, fighting the near-degenerate-Accuracy overfit), pooled into one OOF confusion matrix per (flow, policy) with Recall+Wilson-CI and a nested-method monotonicity check (§30), plus per-policy TPR-vs-FP-count ROC overlays (§31) — superseding the parked §26–§28 OOF ΔTPR/Δlead comparison. A **fixed-operating-point variant** (§32 table, §33 ROC) instead pins `anomaly_thr=0.6` and `centroidZ_thr=0.5`(velocity)/`0.4`(non-velocity), OOF-selecting only the weight knobs by Accuracy and adding `clf_weight+accel_weight`. See confusion_matrix_eval.md.
- **`numerical_velocity()`** — finite-difference centroidZ velocity, an alternative to the radar-reported `centroidVz`.
- **`quadratic_acceleration(centroidZ_history, win=5)`** — causal centroidZ acceleration (`Az`, m/s²) via a backward local quadratic fit; feeds the `accel_extrapolation` / `accel_gate` / `accel_weight` tokens.
- **`clf_weight` classifier cell** (Cell 33) — a leakage-free out-of-fold logistic on per-point Doppler dispersion produces `clf_score_history` (consumed by the `clf_weight` token). The pre-impact onset window is 1 s (`CLF_LOWER_BOUND=10`, `[F−10, F−1]`; `CLF_GUARD=20`); normal stretches are tiled into fixed `L=50`-pattern blocks (`CLF_BLOCK_L=50`, a trailing `< CLF_BLOCK_MIN=25` block merged into the previous), fall regions stay atomic. A `StratifiedGroupKFold(CLF_K=10, shuffle=False)` partition — stratified on per-pattern fall-region membership `_isfall` — is built **once** here (`CLF_FOLDS`/`fold_of`) and reused by the eval (never re-split); it equalizes label-1 *pattern* mass per fold (≈ even fall-*event* count is an emergent consequence of similarly-sized fall groups, not a direct objective). A per-fold train-side radius-9 (`CLF_PURGE_RADIUS=9`) normal↔normal purge removes seam leakage; the invariant `CLF_GUARD >= CLF_LOWER_BOUND + CLF_PURGE_RADIUS` (20 ≥ 19) lets the fall↔normal seam skip purging. See clf_weight.md.

## Datasets

| Dataset | Contents | Use |
|---|---|---|
| DS0 | ~2h normal ADL, no falls | Training/testing (80/20) |
| DS1 | Small mixed dataset (4 falls + other motions) | Illustration only |
| DS2 | 50 falls + 200 normal motions, labeled | ROC evaluation |

DS2 also has derived ground-truth CSVs (`DS2_START_FALLS`, `DS2_PREDICT`, `DS2_PREDICT_FIRSTS`) used by the causal evaluator — see compute_metric_early_predict.md. Multiple recording sessions can be merged with `combine.py` (adjusts GT frame indices automatically). Full descriptions in [data/README.md](data/README.md).

## Known Issues

- `data_pre.py` (root) is the older standalone script predating the notebook's fixes: it still uses the removed `from keras.losses import mse` import and the deprecated `lr=` optimizer keyword. The notebook and `src/mmpredict.py` use the corrected `from keras.losses import mean_squared_error as mse` and `learning_rate=`.

## General Notes and Instructions

### Notebook Editing — MANDATORY
When reading, editing, or making ANY changes to `.ipynb` files, you MUST use the `read_and_update_ipynb` skill. Do NOT use the built-in `NotebookEdit` tool or read `.ipynb` JSON directly. Always invoke the skill first. This applies to `src/mmpredict.ipynb` and any other notebook in the project.

`src/mmpredict.py` is a generated mirror of the notebook (produced by the skill's `nb_to_py.py`). Treat the notebook as the source of truth — do not hand-edit `mmpredict.py`; edit the notebook via the skill, which regenerates the `.py`.
