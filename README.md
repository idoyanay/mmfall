# mmPredict — Early Fall Prediction using 4D MmWave Radar

mmPredict extends the [mmFall](https://github.com/radar-lab/mmfall) project (paper: [arXiv:2003.02386](https://arxiv.org/abs/2003.02386)) from post-hoc fall **detection** to early fall **prediction**. The base project detects falls after they happen using a centered-window algorithm; mmPredict predicts falls before they complete using velocity- and acceleration-based extrapolation and causal anomaly detection.

📘 **[Project Book (PDF)](project_book.pdf)** — full write-up: approach, evaluation protocol, and results.

## What mmFall provides (base project)

- 4D mmWave radar data pipeline (TI AWR1843BOOST point cloud → motion patterns)
- HVRAE (Hybrid Variational RNN AutoEncoder) trained on normal ADL only (semi-supervised)
- `compute_metric`: post-hoc fall detection using a centered 20-frame window
- Datasets DS0/DS1/DS2

## What mmPredict adds

- **`compute_metric_early_predict`** — causal, predictive evaluator using a backward-looking 10-frame window (detection fires at the *end* of the window, so the decision uses only past frames). Detections are clustered, and a cluster counts as a TP only if it fires in the pre-fall window `[GT - lower_bound, GT - prediction_gap]` (default `lower_bound=5`) — i.e. strictly *before* the fall lands, rewarding early prediction. FP counting uses a ground-truth fall-region mask, so detections that occur *during* a real fall are not penalized.
- **Composable detection tokens** — instead of a fixed `method` name, the detector is built from `+`-joined component tokens (e.g. `method='velocity_weight+clf_weight'`), parsed once by `parse_method()`. Any combination of the *live* tokens is reachable; `ALLOWED_TOKENS = {'velocity_weight', 'accel_weight', 'clf_weight'}` and `parse_method()` raises on anything else.
- **Velocity extrapolation + drop-ratio weighting** (`velocity_weight`) — extrapolates centroidZ by `Vz·t` for the candidate drop test **and** lowers the effective anomaly threshold proportionally to the predicted drop, enabling earlier, more sensitive detection.
- **Acceleration tokens** — second-order (`½·Az·t²`) extrapolation, a free-fall acceleration gate, and an acceleration-severity anomaly weight, for earlier detection and fewer false alarms from controlled descents. **Only `accel_weight` is live**: `accel_extrapolation` and `accel_gate` are outside `ALLOWED_TOKENS`, so they were built but never scored. See the [Project Book](project_book.pdf), §*What else we tried, and how it is built*.
- **Supervised Doppler-onset weight** (`clf_weight`) — a leakage-free, per-frame fall-onset probability learned from per-point Doppler dispersion (out-of-fold GroupKFold logistic on DS2), used to lower the effective anomaly threshold where an onset is detected. Improves early-detection TPR/FP within velocity's horizon. See the [Project Book](project_book.pdf), §*The detector in detail* and the leakage-control appendix.

See the [Project Book](project_book.pdf), §*The causal reframing*, for the full algorithm description.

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

Utility scripts (in [`scripts/`](scripts/)):
```bash
python scripts/combine.py --filedir data/DS2/         # merge multiple .npy recordings + .csv ground truth
python scripts/data_visualizer.py --gtfile <raw.npy> --binfile <processed.npy>  # 3D animated point cloud
python scripts/data_analyzer.py --test <test.npy> --prediction <pred.npy> --raw <raw.npy>  # point-by-point inspection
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

### Composable detection tokens

Instead of one fixed `method` name, the detector is assembled from `+`-joined **component tokens** (parsed by `parse_method()`; `canonical_method()` gives an order-independent key for labels/caches). Any combination of the live tokens is valid; the two rows marked *(unreachable)* are rejected by `parse_method()` and are documented only because the code is still there:

| token | candidate (drop test) | anomaly threshold | filter |
|---|---|---|---|
| *(none)* — `drop`/`none`/`''` | raw `Z[end]` drop | binary `loss ≥ thr` | — |
| `velocity_weight` | adds `Vz·t` | weighted `× (1 + scale·ratio^power)` | — |
| `accel_extrapolation` *(unreachable)* | adds `½·clip(Az)·t²` | (also enters the velocity_weight ratio) | — |
| `accel_weight` | — | weighted `× (1 + az_scale·sev^az_power)`, severity from min `Az` | — |
| `accel_gate` *(unreachable)* | — | — | require `min Az ≤ −accel_thr` over the recent window |
| `clf_weight` | — | weighted `× (1 + clf_scale·clf_score^clf_power)`, `clf_score` = supervised onset prob | — |

The candidate drop test is `Z[start_win] − estimated_Z ≥ centroidZ_thr`, where `estimated_Z = Z[end_win]` plus the `Vz·t` term (if `velocity_weight`) and the `½·clip(Az)·t²` term (if `accel_extrapolation`). Examples:

- `method='drop'` (or `''`): raw centroidZ drop + binary anomaly — the causal analogue of the base detector.
- `method='velocity_weight'`: velocity-extrapolated candidate + drop-ratio-weighted anomaly threshold (earlier, more sensitive detection). Setting `weight_scale=0` recovers an unweighted velocity-extrapolated detector.
- `method='velocity_weight+clf_weight'` (**the delivered detector**): the anomaly threshold is the product of the velocity drop-ratio weight (one value per candidate) and a supervised per-frame onset weight.
- ~~`method='velocity_weight+accel_extrapolation+accel_gate'`~~: second-order extrapolation plus a free-fall gate. **Raises `ValueError`** — both tokens are outside `ALLOWED_TOKENS`.
- `method='velocity_weight+accel_weight'`: the anomaly threshold is the **product** of the velocity drop-ratio weight and an acceleration-severity weight — the bar drops further only where a predicted drop and a fall-like downward acceleration co-occur.

See the [Project Book](project_book.pdf), §*What else we tried, and how it is built*, for the acceleration tokens in full.

### Anomaly-threshold weighting

`velocity_weight` lowers the effective anomaly threshold in proportion to the predicted drop:

```
Z_ref = centroidZ_history[start_win]            # standing height before the fall
est   = centroidZ[end_win] + centroidVz[end_win]·t   # candidate's predicted height (+ ½·clip(Az[end_win])·t² if accel_extrapolation)
ratio = max(0, (Z_ref - est) / Z_ref)
weight = 1 + weight_scale · ratio^weight_power  # one value per candidate, constant over the backward anomaly window
effective_threshold = anomaly_thr / weight
```

`accel_weight` multiplies in a second factor `1 + az_scale·sev^az_power`, where `sev` is the g-normalized magnitude of the strongest downward `Az` over the detection pattern (free-fall → 1, non-downward → 0). When both weight tokens are present the two factors multiply. A larger predicted drop — and, with `accel_weight`, a more free-fall-like acceleration — lowers the threshold needed to confirm a fall.

### Ground-truth preprocessing (DS2)

The causal evaluator relies on three ground-truth datasets derived from the raw DS2 annotations (computed in the notebook):

- **`DS2_START_FALLS`** — the precise "body hits ground" frame for each fall, refining the approximate raw annotation.
- **`DS2_PREDICT`** — every frame where the person is on the ground (centroidZ below threshold); used as the fall-region mask (`gt_predict_frames`) for FP filtering.
- **`DS2_PREDICT_FIRSTS`** — the first frame of each on-ground region.

See the [Project Book](project_book.pdf), §*Ground truth* and §*Metrics*, for how these feed the TP/FP/FN scoring.

## Results

The base mmFall project achieves 98% detection out of 50 falls with just 2 false alarms using the post-hoc `compute_metric` evaluator.

The notebook includes ROC curves comparing all three models across:
- Anomaly threshold sweeps (fixed centroidZ threshold)
- CentroidZ threshold sweeps (fixed anomaly threshold)
- Drop vs velocity-based detection at various prediction gaps
- Weighted vs unweighted anomaly detection with various (power, scale) configurations
- Acceleration-based detection (second-order extrapolation + gate) vs weighted-velocity, with per-fall TP/FN and false-positive disagreement analysis

In the notebook's milestone-3 demo cells, `method='drop'` is labeled **Basic-Algorithm** and `method='velocity_weight'` is labeled **MVP-Algorithm**.
