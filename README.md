# mmPredict — Early Fall Prediction using 4D MmWave Radar

mmPredict extends the [mmFall](https://github.com/radar-lab/mmfall) project (paper: [arXiv:2003.02386](https://arxiv.org/abs/2003.02386)) from post-hoc fall **detection** to early fall **prediction**. The base project detects falls after they happen using a centered-window algorithm; mmPredict predicts falls before they complete using velocity- and acceleration-based extrapolation and causal anomaly detection.

## What mmFall provides (base project)

- 4D mmWave radar data pipeline (TI AWR1843BOOST point cloud → motion patterns)
- HVRAE (Hybrid Variational RNN AutoEncoder) trained on normal ADL only (semi-supervised)
- `compute_metric`: post-hoc fall detection using a centered 20-frame window
- Datasets DS0/DS1/DS2

## What mmPredict adds

- **`compute_metric_early_predict`** — causal, predictive evaluator using a backward-looking 10-frame window (detection fires at the *end* of the window, so the decision uses only past frames). Detections are clustered, and a cluster counts as a TP only if it fires in the pre-fall window `[GT - lower_bound, GT - prediction_gap]` (default `lower_bound=5`) — i.e. strictly *before* the fall lands, rewarding early prediction. FP counting uses a ground-truth fall-region mask, so detections that occur *during* a real fall are not penalized.
- **Velocity-based extrapolation** (`method='velocity'`) — uses centroidZ velocity to predict where the person will be `prediction_gap` frames in the future, enabling detection before the fall completes.
- **Weighted anomaly detection** (`weighted=True`) — lowers the effective anomaly threshold proportionally to the severity of the predicted fall, improving sensitivity to large predicted drops.
- **Acceleration-based prediction** (`method='accel'`) — second-order (constant-acceleration) extrapolation of centroidZ plus an acceleration gate, for earlier detection and fewer false alarms from controlled descents. See [src/acceleration_method.md](src/acceleration_method.md).

See [src/compute_metric_early_predict.md](src/compute_metric_early_predict.md) for the full algorithm description.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install tensorflow keras
```

`requirements.txt` pins data/plotting dependencies (numpy, matplotlib, h5py, etc.). TensorFlow/Keras must be installed separately.

## Running

The main entry point is the Jupyter notebook:
```bash
jupyter notebook src/mmpredict.ipynb
```

`src/mmpredict.py` is an auto-generated script version of the same notebook code.

Utility scripts:
```bash
python combine.py --filedir data/DS2/         # merge multiple .npy recordings + .csv ground truth
python data_visualizer.py --gtfile <raw.npy> --binfile <processed.npy>  # 3D animated point cloud
python data_analyzer.py --test <test.npy> --prediction <pred.npy> --raw <raw.npy>  # point-by-point inspection
```

## Models

All three models share input shape `(10, 64, 4)` — 10 frames, 64 points, 4 features (`delta_x, delta_y, z, Doppler`).

| Model | Architecture | Loss | Output |
|---|---|---|---|
| **HVRAE** (proposed) | VAE + SimpleRNN encoder-decoder, decoder outputs (mean, log_var) | Gaussian reconstruction log-likelihood + KL divergence | (10, 64, 8) |
| **HVRAE_SL** (baseline) | Same as HVRAE, decoder outputs mean only | MSE + KL divergence | (10, 64, 4) |
| **RAE** (baseline) | Standard recurrent autoencoder, no variational components | MSE | (10, 64, 4) |

Trained with Adam (lr=0.001), 5 epochs, batch size 8. Saved weights in `saved_model/`.

## Datasets

| Dataset | Contents | Use |
|---|---|---|
| DS0 | ~2h normal ADL, no falls | Training/testing (80/20 split) |
| DS1 | 4 falls + other motions | Illustration |
| DS2 | 50 falls + 200 normal motions, labeled | ROC evaluation |

## Fall Detection Methods

### Base: `compute_metric` (post-hoc)

The original algorithm from the [base mmFall project](https://github.com/radar-lab/mmfall). Uses a 20-frame centered (symmetric) window for both centroidZ drop detection and anomaly matching. A fall is detected when a height drop >= 0.6 m and an anomaly spike above threshold co-occur in the same window. TP matching uses a symmetric +-10-frame window around ground truth.

### Early prediction: `compute_metric_early_predict` (causal)

Adapts the base algorithm into a causal, predictive detector. Construct it as `compute_metric_early_predict(prediction_gap, lower_bound=5)`:

- **Backward-looking 10-frame window** instead of the base's centered 20-frame window. Detection fires at the *end* of the window, so the decision only uses past frames.
- The anomaly spike must appear in a backward buffer of size `lower_bound` ending at the start of the centroidZ window — i.e. the spike must precede the drop.
- **TP matching is one-sided and pre-fall**: a clustered detection counts as TP only if it lands in `[GT - lower_bound, GT - prediction_gap]`, strictly before the fall (one TP per GT fall; rewards early prediction).
- **FP filtering**: non-TP clusters that overlap a real fall region (`gt_predict_frames`, derived from `DS2_PREDICT`) are ignored rather than penalized as false alarms.

Four detection methods via `method=` parameter:
- `method='drop'`: checks if centroidZ dropped by threshold within the backward window (same logic as base, but causal)
- `method='velocity'`: uses centroidZ velocity to **predict** where the person will be `prediction_gap` frames in the future, enabling earlier detection by extrapolating current downward motion
- `method='accel'`: second-order (constant-acceleration) extrapolation — adds a `½·Az·t²` term so the predicted drop anticipates growing downward velocity (earlier detection), plus an optional acceleration gate (`accel_thr`) that requires fall-like downward acceleration near the decision frame (rejects controlled descents). With `Az ≡ 0` it reduces exactly to `method='velocity'`. See [src/acceleration_method.md](src/acceleration_method.md).
- `method='accel_guard_vel'`: the velocity (1st-order) detector **plus an acceleration guard-rail** — a candidate is kept only if some frame in the last `accel_prev_buffer` frames (default 5) had `Az < -accel_guard_thr` (default 2.0). A pure veto to cut false alarms from steady/controlled descents while keeping the same true falls. Use this instead of `accel` when the 2nd-order term doesn't help (steady decline at gap 2–3). See [src/acceleration_method.md](src/acceleration_method.md).

### Weighted anomaly detection (`method='velocity'` and `method='accel'`)

When `weighted=True`, the effective anomaly threshold is lowered proportionally to the severity of the predicted fall:

```
Z_ref = centroidZ_history[start_win]       # standing height before the fall
estimated_Z = centroidZ[j] + centroidVz[j] * prediction_gap * frame_duration

ratio = max(0, (Z_ref - estimated_Z) / Z_ref)
weight = 1 + scale * ratio^power
effective_threshold = threshold / weight
```

A larger predicted drop from the person's own starting height produces a higher weight, lowering the anomaly threshold needed to confirm the fall. Parameters `scale` and `power` control the strength and shape of this relationship. `method='accel'` reuses this same drop-ratio weighting (an acceleration-aware severity term is left as future work).

### Ground-truth preprocessing (DS2)

The causal evaluator relies on three ground-truth datasets derived from the raw DS2 annotations (computed in the notebook):

- **`DS2_START_FALLS`** — the precise "body hits ground" frame for each fall, refining the approximate raw annotation.
- **`DS2_PREDICT`** — every frame where the person is on the ground (centroidZ below threshold); used as the fall-region mask (`gt_predict_frames`) for FP filtering.
- **`DS2_PREDICT_FIRSTS`** — the first frame of each on-ground region.

See [src/compute_metric_early_predict.md](src/compute_metric_early_predict.md) for how these feed the TP/FP/FN scoring.

## Results

The base mmFall project achieves 98% detection out of 50 falls with just 2 false alarms using the post-hoc `compute_metric` evaluator.

The notebook includes ROC curves comparing all three models across:
- Anomaly threshold sweeps (fixed centroidZ threshold)
- CentroidZ threshold sweeps (fixed anomaly threshold)
- Drop vs velocity-based detection at various prediction gaps
- Weighted vs unweighted anomaly detection with various (power, scale) configurations
- Acceleration-based detection (second-order extrapolation + gate) vs weighted-velocity, with per-fall TP/FN and false-positive disagreement analysis

In the notebook's milestone-3 demo cells, `method='drop'` is labeled **Basic-Algorithm** and weighted `method='velocity'` is labeled **MVP-Algorithm**.
