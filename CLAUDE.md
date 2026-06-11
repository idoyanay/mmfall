# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

mmPredict extends the [mmFall](https://github.com/radar-lab/mmfall) project from post-hoc fall detection to early fall prediction using a 4D mmWave radar (Texas Instruments AWR1843BOOST) and a Hybrid Variational RNN AutoEncoder (HVRAE). The system is trained exclusively on normal Activities of Daily Living (ADL), then detects falls as anomalies at inference time — a semi-supervised approach requiring no fall data for training. Our additions are causal/predictive evaluation (`compute_metric_early_predict`), velocity-based extrapolation, weighted anomaly detection, and acceleration-based prediction (second-order extrapolation + an acceleration gate).

The notebook `src/mmpredict.ipynb` is the primary reference for results. The base paper is at https://arxiv.org/abs/2003.02386.

## Documentation Map

This file stays intentionally lean — for full detail, read these instead of duplicating their content here:

- **[README.md](README.md)** — project summary, model table, datasets, and the mmPredict additions (causal evaluation, velocity extrapolation, weighted anomaly detection) with their formulas.
- **[src/compute_metric_early_predict.md](src/compute_metric_early_predict.md)** — the causal/predictive evaluation algorithm in full: detection window, TP/FP/FN matching, weighted anomaly detection, and ground-truth preprocessing.
- **[src/acceleration_method.md](src/acceleration_method.md)** — the acceleration-based detector (`method='accel'`): motivation, second-order extrapolation, the acceleration gate, and the causal quadratic `Az` estimator.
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
- **`compute_metric_early_predict(prediction_gap, lower_bound=5)`** — our causal predictor. `detect_falls(..., method='drop'|'velocity'|'accel'|'accel_guard_vel', weighted=..., centroidAz_history=..., accel_thr=..., g_clamp=9.8, accel_prev_buffer=5, accel_guard_thr=2.0)`, `find_tpfpfn(..., gt_predict_frames=...)`, `cal_roc_anomaly` (sweeps anomaly threshold, fixed centroidZ=0.6), `cal_roc_centroid` (sweeps centroidZ threshold, fixed anomaly=5). `method='accel'` adds second-order (constant-acceleration) extrapolation plus a recent-window acceleration gate; `method='accel_guard_vel'` is the velocity (1st-order) detector plus an acceleration guard-rail veto (`Az < −accel_guard_thr` somewhere in the last `accel_prev_buffer` frames) — see acceleration_method.md. Base causal algorithm: see compute_metric_early_predict.md.
- **`numerical_velocity()`** — finite-difference centroidZ velocity, an alternative to the radar-reported `centroidVz`.
- **`quadratic_acceleration(centroidZ_history, win=5)`** — causal centroidZ acceleration (`Az`, m/s²) via a backward local quadratic fit; feeds `method='accel'`.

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
