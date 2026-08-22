# Update — `clf_weight` logistic regression: wider onset window + balanced, purged StratifiedGroupKFold

> **Scope:** two updates to the `clf_weight` Doppler-onset classifier — **(A)** widen the pre-impact
> onset window to 1 s, and **(B)** balance the out-of-fold cross-validation by chunking the normal-motion
> regions into fixed-length blocks with a leakage-purged split. (B) is a **balance / efficiency
> hardening — NOT a leakage fix**: labeled positives and labeled normals never share a frame (with the
> widened window the nearest are **11** patterns apart, still past the 9-frame overlap horizon — preserved
> by the invariant below).

## Terminology (read first)

- **Pattern `p`** = the 10-frame window over **frames `[p, p+9]`**. It is the unit the model scores: one
  feature vector, one `clf_score_history[p]`. All histories have **one entry per pattern**.
- **Block / group** = a contiguous range of **pattern indices** (e.g. patterns 1000–1049). The split's
  *samples* are patterns; its *groups* are blocks; **each pattern belongs to exactly one block.**
- Because patterns are stride-1, adjacent blocks' **frame footprints overlap by 9** (pattern 1049 covers
  frames [1049–1058], pattern 1050 covers [1050–1059]). That 9-frame overlap is the only leak, and the
  purge removes it. The **groups themselves stay disjoint** (one pattern → one block) — we do **not**
  overlap groups.

## Decision — what should be

### (A) Widen the positive onset window
- **Set `CLF_LOWER_BOUND = 10`** (was 5): the pre-impact region labeled fall-onset becomes
  `[F−10, F−1]` = **1 s** (was 0.5 s).

### (B) Balance the cross-validation folds
- **Keep fall-regions atomic** (unchanged): each fall ± guard, `[F−CLF_GUARD, on-ground-end+CLF_GUARD]`,
  stays one group, never split.
- **Split each normal stretch into contiguous `L = 50`-pattern blocks**, each its own group (merge a
  trailing remainder `< 25` into the previous block). Today a whole normal stretch is a single group
  ranging **~200 → ~20 000 patterns (~100× skew)**, so folds are wildly unequal and "train on (k−1)/k of
  the data" is **not actually true**. L=50 blocks make the folds ≈ equal.
- **Full test coverage:** pattern-index blocks tile every pattern → **every pattern is tested exactly
  once** (in its own block's fold), independent of the purge.
- **Kill the 9-frame seam leak with a per-fold train-side purge (radius 9, no embargo):** when a block is
  in the test fold, drop from *that fold's **train** set* any pattern within **9 pattern-indices** of a
  test pattern. Purged patterns are still tested in their own fold → coverage preserved (**never delete
  patterns**).
- **Purge normal↔normal seams only — skip fall↔normal seams.** `CLF_GUARD` already isolates the labeled
  positives from neighboring normal blocks on **both** sides (previous block ends `F−21`, first positive
  `F−10` → gap **11 ≥ 10**; next block ≥ 22 away). The only fall-seam overlaps involve excluded `−1`
  guard patterns, whose scores sit outside the detector's decision window → harmless. **This rests on
  labeling `clf_y = 0` over exactly `~_isfall`** (the complement of every fall region incl. guard +
  on-ground extension), *not* a symmetric `[F−guard, F+guard]` mask: otherwise the right guard band beyond
  the on-ground plateau is labeled `0` yet sits **inside the fall group**, where the normal↔normal purge
  can't reach it — leaving it 1 pattern from the next normal block across the seam (a leak the unit-check
  catches). Excluding it (`−1`, like the left guard band) is both the fix and the honest label (post-fall
  recovery is ambiguous, not clean normal).
- **The purge never removes a positive** — positives live in fall-groups (purge skipped there) and normal
  blocks are pure label-0 by construction. So it only thins the over-abundant **negative** class
  (≈ `0.36/k` of train ≈ **3.6 % at k=10**) → negligible effect on a 3-feature logistic.
- **`k = 10`.** Every pattern is scored once for any k (folds ≠ coverage); k is chosen for the **90/10**
  train ratio and ~5 falls per test fold — **not** for the purge (≈free either way). The splitter is
  **`StratifiedGroupKFold(10, shuffle=False)`**, stratified on per-pattern fall-region membership
  (`_isfall`): this balances the falls across folds instead of leaving them clumped by index (plain
  `GroupKFold` balances *patterns* per fold, not falls). `shuffle=False` makes the partition a
  reproducible, deterministic function of `(strat_y, groups)`. Because `StratifiedGroupKFold` keeps each
  group whole-in-fold exactly like `GroupKFold` — only the fold *assignment* of whole groups changes — the
  radius-9 purge and the leakage argument below are **unchanged**. **Nuance:** the stratification equalizes
  the **label-1 pattern mass** per fold; the ≈even **fall-event count** (~5/fold) is an *emergent*
  consequence of the fall groups being similarly sized, not a direct objective. This k **and the
  same partition are shared with the evaluation stage** (see UPDATE_EVALUATION.md).

> **Invariant (assert in code): `CLF_GUARD ≥ CLF_LOWER_BOUND + 9`** — now **20 ≥ 10 + 9 = 19, margin 1**.
> This is exactly what lets us skip the fall-seam purge. If the onset window widens further or the guard
> shrinks, the previous normal block overlaps the positives → reinstate the fall-seam purge or restore the
> margin.

## Change from current code (`src/mmpredict.py:3013-3080`)

| | Current | After |
|---|---|---|
| Onset window | `[F−5, F−1]` = 0.5 s (`CLF_LOWER_BOUND=5`) | **`[F−10, F−1]` = 1 s (`=10`)** |
| Fall-region | atomic group (± guard) | **unchanged** |
| Normal stretch | **one** atomic group (200–20 000 patterns) | **contiguous `L=50` blocks**, each its own group |
| Overlap safety | atomic groups + guard band | **+ per-fold train-side purge (radius 9, normal↔normal seams only)** |
| Folds | `GroupKFold(5)`, imbalanced | **`StratifiedGroupKFold(10)`, balanced (stratify on fall-region membership); partition shared with eval** |

## Tasks

1. **Set `CLF_LOWER_BOUND = 10`** (1 s onset; was 0.5 s) and re-check the positive class isn't diluted
   (OOF AUC must hold).
2. **Chunk the `_isfall == False` runs into `L=50`-pattern blocks** (merge trailing remainder `< 25`),
   each a group — replace the single-group-per-stretch assignment.
3. **Custom split:** `StratifiedGroupKFold(10, shuffle=False)` (stratify on per-pattern fall-region
   membership `_isfall`, so falls are ≈ balanced across folds; `shuffle=False` for a reproducible shared
   partition) **+ per-fold train-side purge** (radius 9) at **normal↔normal** seams; **skip fall↔normal**
   seams. The whole-group property is identical to plain `GroupKFold`, so the purge logic is unchanged.
   Unit-check: *no labeled train pattern is within 10 of any labeled test pattern.*
4. **Assert the invariant** `CLF_GUARD ≥ CLF_LOWER_BOUND + 9`.
5. **Keep fall-regions atomic** (no change).
6. **Re-run and compare** OOF AUC (pre vs vigorous / quiet / all-normal) and downstream gap=2 TPR/FP
   against current. **Expect a small change** (this is hardening); (A) shifts the positive class — watch
   its effect separately.

## Notes / caveats

- **"iid" overstates it** — radius-9, no-embargo guarantees *no shared frames*, not independence (motion
  stays autocorrelated just past 9 frames; accepted).
- **DS2 is one continuous recording** (`data/README.md`) → fixed-length blocks are the correct unit. *If
  DS2 is ever rebuilt by merging recordings via `scripts/combine.py`, prefer real session boundaries as groups.*
- The detector reads `clf_score_history[j]` at candidate frames **anywhere** → purge train-side rather
  than delete patterns.
- **(B)'s justification rests on the skew being real** — confirmed: normal-stretch sizes range
  ~200 → ~20 000 patterns. The empirical check (task 6) still decides whether it moves the headline.
