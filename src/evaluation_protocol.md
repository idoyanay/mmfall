# Evaluation protocol: sensitivity-at-a-false-alarm-budget and earliness

How to use two confidence-interval-based metrics to **compare detector configurations** (the
composable token methods — `drop`, `velocity_weight`, `velocity_weight+accel_weight`,
`velocity_weight+clf_weight`, …) on DS2, and the knob-selection process that has to surround them for
the numbers to be honest.

These two metrics are meant to **replace a single-point F1/F2** as the headline for ranking methods.
F-beta reports one operating point on the 50 evaluation falls and is blind to *earliness*; the metrics
below are deployment-meaningful, threshold-disciplined, and carry an uncertainty estimate:

1. **Sensitivity at a fixed false-alarm budget** — *of the falls, how many do we catch while keeping
   false alarms within a tolerable budget?* Reported with a confidence interval (CI).
2. **Earliness (lead-time) at a matched operating point** — *given that we catch a fall, how many
   frames before impact?* Compared **paired** between two methods, with a CI.

They are **co-primary**: read together, not collapsed into one score. A method is unambiguously better
only if it wins (within CIs) on *both*; otherwise it is a trade-off to surface, not hide.

> The hard part is not the two metrics — they are simple arithmetic once the configuration is fixed.
> The hard part, and most of this document, is choosing the detector's knobs **without looking at the
> falls you score on**. Done wrong, every comparison is optimistically biased and near-ties between
> tokens look real when they are noise.

For the underlying definitions (causal window, TP/FP/FN, the on-ground false-positive mask) see
[compute_metric_early_predict.md](compute_metric_early_predict.md); for the tokens whose knobs you are
selecting see [acceleration_method.md](acceleration_method.md) and [clf_weight.md](clf_weight.md).

---

## 0. Preconditions

- The **anomaly model (HVRAE) is already trained on normal ADL only and is fixed.** It emits a
  per-frame reconstruction-loss signal; nothing below retrains it. These metrics evaluate the
  **detector configuration layered on that signal**, not the autoencoder.
- The causal pre-impact window — `[F − lower_bound, F − prediction_gap]` around each ground-truth
  hit-ground frame `F` — and the on-ground false-positive-immunity mask are as defined in
  compute_metric_early_predict.md. `prediction_gap` and `lower_bound` are **design choices fixed before
  evaluation**, not tuned to flatter a method.
- The **unit of evaluation and of resampling is the fall (event)** — DS2 has ~50. Frames are *not*
  independent units (stride-1 windows overlap 9 of 10 frames).

---

## 1. Why out-of-sample knob selection is mandatory

The detector is not parameter-free. It has:

- a **decision threshold** on the anomaly signal (the operating point),
- a **drop threshold** on centroid height,
- per-token **shape knobs** — the velocity weight's scale/power, the acceleration-gate threshold, the
  acceleration- and clf-weight scales,
- and, for `clf_weight`, a **supervised onset classifier** that itself is trained.

If you sweep these over the 50 evaluation falls and report the best-scoring config, you have fit the
knobs to the test set. The reported number is optimistic, and — worse for a token comparison — the
*ranking* between two near-tied methods becomes unreliable, because each method got to pick its luckiest
config on the same falls.

**So: yes — for an honest evaluation the knobs must be fixed out-of-fold (OOF).** Every fall you score
must be scored with a configuration chosen from *other* data only. The all-50 in-sample best may be
printed as a diagnostic but **must never be cited as the result.**

---

## 2. How each knob is fixed

### 2.1 The decision threshold → *calibrate* it, don't sweep-and-pick

Do not treat the anomaly threshold as a free dial to maximize. Convert it into a **calibration against a
deployment constraint**:

1. Choose a **false-alarm budget `B`** — e.g. *"≤ 3 false-alarm clusters over DS2"*, or a rate such as
   *"≤ 1 false alarm per hour"*. This is the caregiver-nuisance ceiling and is a **design choice fixed
   in advance**.
2. The code should set the threshold to the **smallest value whose false-alarm count stays within `B`**
   on the data it is allowed to see. Smallest-within-budget = most sensitive and earliest while still
   honoring the constraint.

Caveat the code must respect: the false-alarm count is **not monotone** in the threshold, so it should
scan from a high threshold downward and stop at the first violation — taking the *left edge of the
within-budget plateau*, not merely the first threshold that happens to pass.

This single change removes the largest source of threshold cherry-picking and makes the operating point
mean something deployable.

### 2.2 The shape knobs → selected out-of-fold (Section 3)

Searched on held-in falls, applied to the held-out fall. Include the "channel off" setting (e.g.
scale = 0) in the grid so selection can *decline* a token that does not help.

### 2.3 The supervised onset classifier (only if a method uses `clf_weight`)

It must be trained **leakage-free**. Because stride-1 windows from one fall are near-duplicates, all
windows of a fall (plus a guard band) must form a **single group**, and a **grouped K-fold** must be
used so a fall's windows never straddle train/eval. The onset score consumed during evaluation must come
from a fold **that never saw that fall**. (For deployment you would refit on all labelled data; the
grouped-OOF scores are only for honest evaluation.) See clf_weight.md.

---

## 3. The out-of-fold selection loop (leave-one-fall-out / nested CV)

For one method, the code should, **per held-out fall `f`**:

1. Remove `f` from the fall set.
2. On the **remaining falls** (plus the normal data used for false-alarm counting): for each shape-knob
   combination in the grid, **calibrate the threshold to budget `B`** (§2.1) and measure the **in-fold
   catch rate**.
3. **Select the in-fold-best** combination. A sensible objective is in-fold catch rate, tie-broken by
   mean lead-time, then by false-alarm headroom / fewer active channels (prefer the simpler config).
4. **Freeze** that (shape knobs + calibrated threshold) and apply it to `f` **alone**: record whether
   `f` is caught and, if so, its lead-time.

Aggregate across all folds:

- **OOF catch rate** = (folds whose held-out fall was caught) / (number of folds) — the **honest
  headline TPR**.
- **OOF lead-time distribution** — the leads of the caught held-out falls.

Three rules that keep this honest:

- The in-sample all-50 sweep is a **diagnostic only**; never the reported result.
- **Selecting which *method* wins on the same OOF scores is a mild, residual optimism** (a small grid
  and few methods). Mitigate by reporting the **whole comparison table**, not a single cherry-picked
  winner. If you need a clean untouched number, hold out a **TEST subset of falls used in no selection
  step** and report on it exactly once.
- **Shipping a config ≠ reporting performance.** To ship, aggregate the per-fold winners (e.g. the modal
  config, or the per-knob median snapped to the grid) and re-calibrate the threshold on all data. But
  the performance you **claim** is the OOF number with its CI — not the shipped config's in-sample TPR.

---

## 4. Metric 1 — Sensitivity at a fixed false-alarm budget (with CI)

**What it is.** At the budget-calibrated operating point, the OOF catch rate
`p̂ = caught / total` — a binomial proportion over the falls.

**How to produce it.** Run the §3 loop at budget `B`; that yields `caught` out of `n` falls. Then attach
a CI.

**Which CI, and why:**

- **Wilson score interval — the default for the single-method headline.** It is the analytic CI for a
  proportion and stays sensible at small `n` and near 0 or 1, exactly where the naive Wald interval
  `p̂ ± 1.96·√(p̂(1−p̂)/n)` fails (Wald reports *zero width* at a perfect `n/n`, claiming impossible
  certainty). The code should compute, for `p̂ = k/n` at 95% (`z = 1.96`):

  ```
  center = (p̂ + z²/2n) / (1 + z²/n)
  half   = ( z / (1 + z²/n) ) · √( p̂(1−p̂)/n + z²/4n² )
  CI     = [center − half, center + half]      clipped to [0, 1]
  ```

  Report as: **"OOF-TPR @ ≤B false alarms = p̂, 95% CI [lo, hi]."**

- **Bootstrap over falls — for comparing two methods.** Resample the `n` fall outcomes with replacement
  many times, recompute the rate each time, take the 2.5th/97.5th percentiles. For a single method this
  agrees with Wilson. For an **A/B** the code should resample the falls **once per replicate and apply
  the *same* resample to both methods**, then take the CI of the **difference `ΔTPR`**. Comparing two
  separate per-method CIs and checking whether they overlap is a weaker, often-misleading test — the
  paired difference is the correct object.

**How to read it.** Compare methods **at the same budget `B`**. A method is better on this axis only if
the **paired `ΔTPR` CI excludes 0**.

**Pitfalls.**
- `B` is fixed *before* evaluation. Tuning `B` until a method looks good reintroduces the leak.
- With ~50 falls the CI is wide; a few-fall gap is frequently not significant. **The CI is the result** —
  reporting "0.92 vs 0.90" without it is exactly the unreliability this metric removes.

---

## 5. Metric 2 — Earliness (lead-time) at a matched operating point (paired, with CI)

**What it is.** For each *caught* fall with hit-ground frame `F`:

```
lead (frames) = F − (earliest detection inside [F − lower_bound, F − prediction_gap])
lead (seconds) = lead × 0.1        # 10 fps
```

Summarize each method by the **median** lead (robust to the heavy tails a few very-early fires produce).

**Two requirements that make the comparison fair:**

1. **Matched operating point.** Compare both methods at the **same false-alarm budget `B`**. Earliness
   is only interpretable against a fixed false-alarm cost — a method allowed *more* false alarms fires
   earlier for free, so an unmatched lead comparison is meaningless.
2. **Compare on falls *both* methods catch (paired).** Lead-time is undefined for a missed fall.
   Restrict to the **intersection** of falls caught by both methods and form **per-fall differences**
   there. State this explicitly: it is a selection effect. A method that also catches *harder, later*
   falls includes events the other missed, which can drag its *raw mean* lead down even though it is
   strictly better — pairing on the intersection removes that confound. (Misses belong to Metric 1; do
   not re-penalize them here.)

**The test, on the intersection differences `dᵢ = lead_A,i − lead_B,i`:**

- **Wilcoxon signed-rank** on `{dᵢ}` → a p-value for *"the paired lead difference is centered at 0."*
  Non-parametric (no normality assumption), appropriate for tens of paired falls.
- **Paired bootstrap over the matched falls** → a CI on the **median `Δlead`** (resample the matched
  falls, recompute the median difference, percentile CI). Report the CI **with** the p-value.

**How to read it.** *"Median lead `A − B` = +d frames (= +0.1·d s), 95% CI […], Wilcoxon p = …"*.
A real earliness gain ⇔ the CI excludes 0 / the p-value is small.

**Pitfalls.**
- Do **not** compare two independent per-method lead CIs — overlap does not imply "no difference."
- Do **not** mix operating points between the two methods.
- **Report the number of intersection falls** — it is the effective sample size, smaller than 50, and it
  sets the statistical power.

---

## 6. End-to-end comparison recipe

To compare, e.g., `velocity_weight` vs `velocity_weight+accel_weight`:

1. **Fix the design choices first:** false-alarm budget `B`, and the `prediction_gap` / `lower_bound`
   window. Record them.
2. If a method uses `clf_weight`, **train the onset classifier leakage-free** (§2.3).
3. For **each** method, run the **OOF selection loop** (§3) → OOF-TPR @ `B`, plus the per-fold
   caught/lead records.
4. **Metric 1:** Wilson CI on each method's OOF-TPR; **paired-bootstrap `ΔTPR` CI** between the two.
5. **Metric 2:** on the **intersection** of caught falls, **paired Wilcoxon + paired-bootstrap CI** on
   the median `Δlead`.
6. **Read both axes jointly.** A method dominates only if it is ≥ on *both* TPR and lead within CIs.
   If it trades (more falls but later, or fewer but earlier), surface the trade-off — do not collapse it
   into one number.
7. **Fix and record the RNG seed** (bootstrap, and any DEV/TEST split) so the CIs reproduce exactly.

---

## 7. Reporting template

| Method | OOF-TPR @ ≤B FA | 95% CI (Wilson) | Median lead (s) | Δlead vs base (CI), Wilcoxon p | n (intersection) |
|---|---|---|---|---|---|
| velocity_weight (base) | … | […, …] | … | — | — |
| velocity_weight+accel_weight | … | […, …] | … | +… ([…, …]), p=… | … |

Alongside the table, **state the honesty conditions** so a reader can trust it:

- the budget `B` and why it was chosen;
- that all knobs were fixed **out-of-fold** (and the threshold **calibrated**, not swept);
- the residual method-selection optimism, and whether a held-out TEST subset was used;
- the intersection size for the lead comparison;
- the RNG seed.

---

## 8. Caveats

- **~50 falls ⇒ wide CIs.** Resolving small differences needs *more events*, not a different metric. The
  CI is not decoration — it is the finding.
- These metrics evaluate the **detector configuration**, not the HVRAE; the autoencoder is trained on
  normal-only data upstream and held fixed here.
- **Resample the fall, never the frame** — overlapping windows make frame-level resampling wildly
  overconfident.
- The **budget and window are frozen before evaluation.** Tuning them post-hoc reintroduces exactly the
  leakage this protocol exists to remove.
- A single utility/cost score that folds earliness and the miss/false-alarm asymmetry into one number is
  a possible *complement* (decision-theoretic ranking), but it requires elicited weights and a
  sensitivity sweep — out of scope here; keep the two axes explicit.
