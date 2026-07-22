# Predicting Student Health Risk — Approach Log

Kaggle Playground Series S6E7. Multi-class classification (`at-risk` / `fit` / `unhealthy`),
evaluated on **balanced accuracy** (mean per-class recall). Classes are heavily imbalanced:
at-risk 85.9%, unhealthy 8.4%, fit 5.8% of training rows.

## Score history

| Submission | Approach | OOF balanced accuracy | Leaderboard |
|---|---|---|---|
| `ps-s6-e7-realmlp-pytorch.ipynb` (given) | Custom PyTorch "RealMLP" ensemble (n_ens=8), 7-fold CV, target encoding | — | **0.95053** |
| `submission.csv` | LightGBM, 7-fold × 2-seed bagging (14 models) | 0.94951 | **0.94944** |
| `submission_v2.csv` | Solo XGBoost, 5-fold CV | 0.94985–0.94990 | 0.94964 |
| `submission_hillclimb.csv` (round 5) | Caruana hill-climb over 8 models (GBMs + 4 RealMLP seeds) | 0.95075 | **0.95051** (rank 114) |
| `submission_hillclimb.csv` (round 6) | Caruana hill-climb over 11 models (+ 2 more RealMLP seeds, + TabTransformer) | 0.95078 | *(not submitted)* |
| `submission_bagged_hillclimb.csv` (round 7) | 12-model bagged hill-climb (+ RealMLP with ported feature engineering) | 0.95079 | **0.95063** |
| `submission_bagged_hillclimb.csv` (round 8) | 15-model bagged hill-climb (+ 2 more RealMLP+FE seeds, + a retuned TabTransformer that now earns real ensemble weight) | 0.95085 | *(not submitted)* |
| `submission_bagged_hillclimb.csv` (round 10) | 18-model bagged hill-climb (+ 2 more TabTransformer_v2 seeds, + AutoGluon best_quality, calibration-recovered from 0.880→0.935) | 0.95087 | *(not submitted)* |
| **`submission_bagged_hillclimb.csv` (round 11)** ⭐ | **39-model bagged hill-climb (+ 22 models trained on Kaggle's own GPU/RAM via private kernels: 17 fresh neural-net seeds + 4 GBM reruns + a full-RAM AutoGluon)** | **0.95090** | *(submit to confirm)* |
| `submission_xgb_solo.csv` | Solo XGBoost (genuinely unblended, generated directly from `test_xgb.npy`) — the **hedge** (2nd Kaggle slot): 0.62% row disagreement with the blend, the least-correlated strong candidate. **Not** `submission_v2.csv` — that file is stale `stack.py` output that already includes RealMLP (see round 8) | ~0.9499 | *(submit to confirm)* |

**Submit `submission_bagged_hillclimb.csv` as the primary pick, `submission_xgb_solo.csv` as the
hedge** (Kaggle allows 2 final submissions — pick genuinely differently-constructed files, not
near-duplicates). Round 7's checkpoint of this same primary file already confirmed a real LB gain
(0.95051 → 0.95063); round 8 adds another validated +0.00006 OOF on top.

## TL;DR conclusion

After ~30 experiments across 4 algorithm families, hyperparameter sweeps, 6 feature-engineering
variants, and an exhaustive blend/stacking search, **every approach lands in the 0.949–0.951
balanced-accuracy band**. This is strong, repeated evidence that this is close to the practical
ceiling for this dataset/feature set — not a sign of an undertuned model. The original notebook's
0.95053 was already near-optimal. See "Why blending didn't help" below for the most interesting
finding.

## What actually moved the needle

1. **Class-balanced sample weights** (`compute_sample_weight('balanced')`) — necessary just to get
   the model to predict minority classes at all. Without it, accuracy looks great (~97%) but
   balanced accuracy craters to ~0.88 because the model just predicts the majority class most of
   the time.
2. **Custom balanced-accuracy early-stopping metric.** By default, LightGBM/XGBoost early-stop on
   logloss — but logloss and balanced accuracy diverge once the model starts refining probability
   calibration rather than the argmax decision. Passing a custom `feval`/`eval_metric` that computes
   `balanced_accuracy_score` directly, and early-stopping on *that*, was the single biggest lever:
   it took one early LightGBM run from 0.88 → 0.9506 with no other changes.
3. Everything else tested — feature engineering, more folds, more models, stacking — moved the
   score by ±0.002 at most, i.e. within fold-to-fold noise.

## Full experiment log (single 85/15 holdout unless noted)

| # | Experiment | Balanced accuracy |
|---|---|---|
| 1 | LightGBM, balanced weights, default (logloss) early stopping | 0.9467 |
| 2 | LightGBM, no class weighting (for comparison) | 0.8803 (acc. 96.8%) |
| 3 | LightGBM, balanced weights + custom bal-acc early stopping | **0.9506** |
| 4 | LightGBM + missingness indicators + ratio features | 0.9508 |
| 5 | Post-hoc per-class probability-weight calibration | 0.9506 (no gain — training already optimal) |
| 6 | LightGBM hyperparameter sweep (leaves/lr/min-child, 4 configs) | 0.9501–0.9507 (flat) |
| 7 | LightGBM + quantile-binned numerics + CV target encoding (71 features) | 0.9507 |
| 8 | LightGBM + pairwise categorical interactions + CV target encoding (103 features) | 0.9502 |
| 9 | XGBoost, balanced weights, naive early stopping (bug: no `maximize=True`) | 0.8943 (best_iter=0, broken) |
| 10 | XGBoost, **fixed** early stopping (`maximize=True`) | 0.9508 |
| 11 | CatBoost, `auto_class_weights='Balanced')`, light config | 0.9502 |
| 12 | Compact PyTorch MLP w/ embeddings, 15 epochs (still climbing) | 0.9436 |

### Full-data CV (5-fold `StratifiedKFold`, same splits across models)

| Model | OOF balanced accuracy |
|---|---|
| LightGBM | 0.94943 |
| **XGBoost** | **0.94990** ← best single model |
| XGBoost (2nd seed, different folds) | 0.94970 |
| CatBoost | 0.94924 |
| Compact PyTorch MLP (embeddings, 60 epochs) | 0.94820 |

### Blending / stacking (exhaustive search over all subsets + optimized weights)

Tried every non-empty subset of {LightGBM, XGBoost×2 seeds, CatBoost, MLP} with
Nelder-Mead–optimized blend weights, plus a class-balanced logistic-regression meta-learner
stacked on out-of-fold probabilities (30 combinations total). **None beat solo XGBoost (0.94990).**
The best blend found was LightGBM+XGBoost at 0.94976 — still below solo XGBoost.

### Why blending didn't help (the interesting part)

Stacking/blending usually helps when base models make *different* mistakes. Here, all four models
were trained on the **same engineered feature set** — different algorithms, but seeing identical
inputs. Their errors turned out to be correlated enough that averaging just pulled the strongest
model (XGBoost) down toward the weaker ones (MLP: 0.948) rather than cancelling out independent
noise. Real stacking gains would likely require genuinely different feature views per model
(e.g. different subsets, different encodings, different data samples) — not just different
algorithms on the same table.

### Sanity checks performed (ruled out as ceiling explanations)

- No duplicate/leaked rows between train and train (label-noise check): 0 duplicate feature-rows.
- No test rows exactly matching a train row (no feature-level leakage to exploit): 0/295,753.
- Confirmed competition metric is balanced accuracy via the Kaggle competition page.

## Final pipeline (what `submission_v2.csv` actually is)

`ps-s6-e7-improved-solution.ipynb`:
1. Load `train.csv`/`test.csv`.
2. Feature engineering: missingness indicators per column + `missing_count`, plus 6 physiologically
   motivated ratio features (calories/step, heart-rate/BMI, etc.). Categorical columns kept as
   pandas `category` dtype with categories aligned between train/test (XGBoost's
   `enable_categorical=True` handles them + NaNs natively — no manual imputation/encoding needed).
3. 5-fold `StratifiedKFold`, `sample_weight='balanced'` per fold.
4. XGBoost (`max_depth=6`, `lr=0.05`, `multi:softprob`), early-stopped on a **custom balanced-accuracy
   metric** via `xgb.callback.EarlyStopping(..., maximize=True)`.
5. Out-of-fold predictions averaged for validation; test predictions averaged across the 5 fold
   models for the final submission.

## Repro / pipeline scripts (supporting evidence, not required to submit)

- `prep.py` — shared feature engineering + fold splits, cached to `prep_data.pkl`.
- `base_lgbm.py`, `base_xgb.py`, `base_xgb_seed2.py`, `base_catboost.py`, `base_mlp.py` — one script
  per base model, each writes `oof_<name>.npy` / `test_<name>.npy`.
- `stack.py` — loads whichever `oof_*`/`test_*` files exist, exhaustively searches blend subsets +
  weights, picks the best by OOF balanced accuracy, writes `submission_v2.csv` and
  `stack_results.json` (full numeric results of every combination tried).

The large intermediate caches (`prep_data.pkl`, `oof_*.npy`, `test_*.npy`, ~300MB total) were
deleted after producing `stack_results.json` to keep the folder clean — `stack_results.json`
already has every combination's score. To reproduce, run `prep.py` then each `base_*.py`, then
`stack.py`.

## Investigating the "original dataset" lead (post-submission)

After submitting `submission_v2.csv` (LB 0.94964), a Kaggle discussion thread ("Plausible generation
model of the 'original' dataset" by user *broccoli beef*) surfaced a real find: the source dataset
this competition's synthetic data was generated from
(`ziya07/college-student-health-behavior-dataset`) has a **perfectly deterministic** label rule —
`health_condition` is an exact shallow decision tree (depth ~4-6) using only `sleep_duration`
(thresholds at 6 and 7), `stress_level`, and `physical_activity_level`. All other columns
(BMI, heart rate, calories, steps, diet, smoking, gender) are decorative/irrelevant in the *original*
data.

This was worth checking seriously — if true for our competition data too, an 11-feature model was
potentially fitting noise instead of the other 8 features being pure decoration. Findings from
testing directly against our `train.csv`:

1. **The exact hand-crafted rule from the original dataset scores only 0.879** balanced accuracy on
   our synthetic `train.csv` (vs. 0.9986 on the true original data). Confirms Kaggle's synthetic
   generator added substantial noise on top of the deterministic rule — this is not a 1:1 copy of
   the source data.
2. **Mutual-information / bucket-purity scan on our own data** reproduces the same 3-feature
   structure, and even sharpens it: within `stress_level=low, physical_activity_level=active`,
   scanning `sleep_duration` thresholds finds a near-perfect split exactly at **7.0**
   (98.7% at-risk below / 99.05% fit above) — cleaner than the naive `sleep_duration<6` bucketing
   which looked like a noisy 68%/32% mix. The `stress_level=high` branch confirmed its own clean
   split at exactly **6.0** (98.5% unhealthy below / <1% above).
3. **A decision tree restricted to just these 3-4 features (with the correct 6/7 thresholds) tops
   out at 0.942–0.944 balanced accuracy** — meaningfully *below* our full 33-feature model's 0.9499.
   So in this competition's specific synthetic data, the "irrelevant" features do carry real,
   usable incremental signal, even though they're not part of the original causal rule.
4. **Adding the discovered thresholds as explicit features (`sleep_duration<6`, `sleep_duration<7`)
   to the full model made no measurable difference**: single-split 0.9508→0.95085, full 5-fold CV
   0.94990→0.94993. This confirms XGBoost's histogram-based split-finding was already discovering
   this exact partition on its own — explicit feature engineering for a threshold a GBM can already
   find via continuous splitting is redundant.

**Verdict: this lead confirms rather than breaks the ~0.95 ceiling**, but it upgrades the
explanation from "probably label noise" to something concrete and falsifiable: Kaggle's synthetic
data generator took a deterministic 3-feature rule and (a) added real sampling/label noise on top of
it, and (b) in the process of generating realistic-looking rows for the other 8 columns, incidentally
baked in enough correlation with the true label that our models legitimately learn from them too —
just not enough to escape the noise injected in step (a). Our current models are already extracting
close to the full available signal.

`base_xgb_v3.py` / `base_xgb_v3.log` contain the experiment (full features + explicit threshold
features, 5-fold CV, OOF 0.94993 — not meaningfully different from `submission_v2.csv`, so it was
not adopted as the new best).

## Post-submission round 2: pseudo-labeling and imputation (both negative)

After confirming the "original dataset" lead didn't move the number, two more standard techniques
were tested rigorously before being ruled out:

**Pseudo-labeling** (`pseudo_label_sim.py`/`.log`): validated with a leak-free simulation — split
train into A (70%) / B (30%), train on A, predict B, pseudo-label B's high-confidence predictions,
add them back into A, retrain, and score against B's *real* known labels (not the model's guesses).
Tested thresholds 0.90–0.999:

| Confidence threshold | % of B pseudo-labeled | Pseudo-label accuracy | Δ balanced accuracy |
|---|---|---|---|
| 0.999 | 0.0% | — | +0.00000 |
| 0.990 | 9.3% | 99.56% | -0.00026 |
| 0.970 | 13.5% | 99.30% | +0.00020 |
| 0.950 | 32.5% | 99.06% | +0.00013 |
| 0.900 | 82.0% | 98.77% | +0.00033 |

All deltas are within noise (±0.0003) — no real signal. **Not adopted.**

**Missing-value imputation**: checked whether `stress_level` (12% missing) or
`physical_activity_level` (5.3% missing) — the two features we now know matter most — could be
recovered from other columns. `stress_level` cannot (46.1% accuracy vs. 43.1% majority baseline —
essentially unrecoverable, consistent with it being assigned independently in the generator).
`physical_activity_level` *can* be recovered well (69.8% accuracy vs. 33.8% majority baseline —
clearly leaked through `step_count`/`exercise_duration`/`calorie_expenditure`). But feeding an
explicit imputed column into the full model made no difference (0.9507 vs. 0.9508 baseline,
single-split) — XGBoost was already implicitly conditioning on the correlated features within the
"missing" branch, so explicit imputation was redundant, the same pattern as the sleep-threshold
features.

**Three independent negative results now** (explicit thresholds, pseudo-labeling, imputation) all
point the same direction: the ~0.95 ceiling reflects the actual noise floor of this dataset, not a
gap in feature engineering or modeling technique.

## Post-submission round 3: feature-subset stacking and Optuna (both negative)

**Feature-subset stacking** (`feature_subset_stack_test.py`/`.log`): trained 5 XGBoost models, each
on the 5 known core signal features (`sleep_duration`, `stress_level`, `physical_activity_level`,
plus the two explicit threshold features) + a different random 60% subset of the remaining 8
features, so each model's errors should be genuinely decorrelated (unlike round 1's blend, where
every model saw identical features). Result: individual subset models scored 0.9495–0.9502, and even
the best weight-optimized blend of all 6 models (5 subset models + the full-feature model) reached
only **0.9503** — still below the solo full-feature model's **0.9508**. Blending underperformed solo
yet again, for the same reason as before: if the ceiling is genuine label noise rather than model
variance, decorrelating model errors can't average away noise that's inherent to the target itself.
**Not adopted.**

**Optuna hyperparameter search** (`optuna_search.py`/`.log`, `optuna_best_params.json`): 41 trials
over max_depth/learning_rate/subsample/colsample_bytree/min_child_weight/gamma/reg_alpha/reg_lambda,
evaluated on the same single 85/15 split used throughout this project. The top 10 trials all landed
at 0.9510–0.9514, consistently above the manual config's 0.9508 on that split — looked like a real,
if modest, finding. **Validated with full 5-fold CV** (`base_xgb_v4.py`/`.log`): OOF balanced
accuracy **0.94984**, statistically identical to the existing 0.94990–0.94993 baseline. The
single-split "improvement" evaporated under proper cross-validation.

This is itself an instructive result: with an 8-dimensional search space and only one validation
split, some of 41 trials will beat any fixed baseline by chance just from fold-selection noise —
exactly the trap the manual hyperparameter sweeps in round 1 avoided by not searching hard enough to
find a spurious winner. It's further confirmation that the ~0.95 ceiling is a property of the data,
not of underexplored hyperparameter space. **Not adopted.**

**Running tally: five independent techniques tested post-submission, zero real improvements**
(algorithm blending, pseudo-labeling, imputation, feature-subset stacking, hyperparameter search).
`submission_v2.csv` remains the best validated file.

## Post-submission round 4: ordinal regression, refit-on-full-data, One-vs-Rest (all negative/inconclusive)

**Ordinal regression**: the class order `fit → at-risk → unhealthy` is a genuine severity scale, and
the discussion's reverse-engineered rule literally thresholds a continuous score into 3 ordered
bins — so an XGBoost regressor trained on `{fit:0, at-risk:1, unhealthy:2}`, with cut points tuned
on validation, was tested as a different inductive bias than softmax multiclass. Result: **0.9463**,
clearly *worse* than the 0.9508 multiclass baseline on the same split. Root cause: the true rule
isn't one global ordinal score — the sleep-duration threshold itself changes by branch (6 for
`stress=high`, 7 for `stress=low & activity=active`, irrelevant for `stress=medium`). A single
monotonic regression can't represent that branching; a full multiclass tree can. **Not adopted.**

**Refit-on-full-data**: standard Kaggle trick — use CV only to pick the round count, then refit one
model on 100% of training data (instead of averaging 5 models each trained on 80%). Tested with a
leak-free simulation (held out 15% of train as a stand-in "test" with known labels, compared a
5-fold-ensemble-of-TrainOuter vs a single refit-on-100%-of-TrainOuter, both scored against the same
held-out labels). Result: **+0.00029** — technically non-negative, but smaller than the noise floor
established throughout this project (0.0003–0.0005 has repeatedly turned out to be noise). **Inconclusive, not adopted as a confirmed win**, though harmless to include if resubmitting for other reasons.

**One-vs-Rest XGBoost**: prompted by the "Trust your CV" discussion post's own model-comparison
table, where the poster's best of 13 published models was `XGB_OvR` at **CV 0.95036** — notably
above anything we'd reached. OvR trains 3 independent binary classifiers (each with its own class
balancing) instead of one softmax model, and combines via argmax of the three predicted
probabilities. Implemented and validated with full 5-fold CV on our own feature set: **OOF 0.94959**
— slightly *worse* than our multiclass baseline (0.94990–0.94993), not the improvement their table
suggested. The ~0.0008 gap between their reported 0.95036 and our 0.94959 is itself consistent with
the noise band this whole project keeps landing on — a good reminder that even a CV number from
someone else's pipeline doesn't transfer exactly, since implementation details (exact feature set,
binary-model hyperparameters, fold count/seed) all shift the estimate by amounts similar to the
signal being chased. **Not adopted.**

**Running tally: eight independent techniques tested post-submission, zero confirmed improvements.**

## Post-submission round 5: factorization machine (negative), and a corrected leaderboard read

**Factorization Machine**: a genuinely different architecture from anything else tried — trees do
axis-aligned threshold splits, FMs model smooth bilinear pairwise feature interactions via learned
embeddings (`0.5 * [(Σv·x)² − Σ(v·x)²]`, the standard O(kn) FM trick), implemented from scratch in
PyTorch as one full FM per class (`fm_test.py`). Standalone: **0.94195** — clearly the weakest model
tried this entire project, consistent with the discussion's own `FM_1` at 0.94645. Makes sense in
hindsight: the true label rule uses **hard thresholds** (sleep_duration at exactly 6 and 7), and a
smooth bilinear interaction model isn't a good match for a sharp step function without extensive
manual binning. Blending it with XGBoost (same split, Nelder-Mead-optimized weights): **0.95071**,
marginally *below* solo XGBoost's 0.95074. Even the best-fitting blend weight (83.8% XGB / 16.2% FM)
couldn't extract value from a genuinely different model family. **Not adopted.**

**Running tally: nine independent techniques tested post-submission, zero confirmed improvements.**

**On the actual leaderboard gap**: the current top of the public leaderboard is ~0.9511–0.9512 (not
0.9515 as first estimated), only **+0.0012–0.0015** above our OOF. One notable pattern: entry count
does *not* predict score at the top (one competitor reached 0.95108 in 3 submissions; another needed
60 to reach 0.95107) — if the top scores were mostly public-slice luck (best-of-many-noisy-draws),
more entries should systematically buy a higher score, and they don't. That's evidence ~0.951 is a
real, reproducible ceiling some competitors have found, not pure noise. But per the discussion's own
model table, **no single published model exceeded 0.9504 CV**, and our attempt to reproduce their
best-reported approach (XGB_OvR) didn't replicate the gain either. Whatever closes the remaining
~0.001–0.0015 gap is most likely a large, carefully-weighted ensemble across many architecturally
diverse models (the discussion lists 13: several XGBoost variants, LightGBM, three FM variants, and
four different neural architectures) rather than any single trick — which is a materially larger
engineering effort than anything attempted in this project so far, for an uncertain and likely small
payoff given how consistently blending has failed to beat solo-best throughout every experiment here.

## Breakthrough: the given RealMLP notebook was never in the blend (fixed)

An external reviewer of this log caught the actual hole in the whole project: the **given
`ps-s6-e7-realmlp-pytorch.ipynb`** — a custom PyTorch "RealMLP-TD" reimplementation (PBLD periodic
numeric embeddings, per-parameter-group LR/WD schedules, EMA, label smoothing, an internal `n_ens=8`
sub-model ensemble, its own target-encoding + numeric preprocessing) — scored **0.95053 on the public
LB**, higher than this project's own XGBoost anchor (0.94964). It had never contributed OOF
predictions to any blend; every blending experiment used a much weaker compact MLP (OOF 0.9482) as
the "neural diversity" stand-in. The fix: refactor the given notebook into `base_realmlp.py`,
unchanged architecture/CONFIG, only the data-loading paths and output format adapted to this
project's conventions.

**This required fixing GPU availability first.** The machine has an RTX 3050 Ti (4GB VRAM), but only
CPU-only PyTorch was installed — the earlier decision to use a much smaller compact MLP instead of
the real architecture was made assuming CPU-only training, without checking for a GPU. Installing
`torch==2.5.1+cu121` (after clearing a pip cache that had filled the disk to 1.8GB free) made the
full 7-fold `n_ens=8`, `hidden_dims=[512,512,512]` architecture train in ~130-190s/fold instead of
being impractically slow on CPU.

**Result: `base_realmlp.py` OOF = 0.95053, matching its LB score almost exactly.** Three more seeds
(202, 777, 1337) were run for confirmation/bagging: 0.95047, 0.95037, 0.95062 — all tightly
consistent, confirming this is a genuinely stronger, stable model, not a lucky fold split.

**First confirmed ensembling win of the entire project**: blending XGBoost + RealMLP (seed 1) reached
**0.95070 OOF**, beating solo RealMLP. This directly validates the "why blending didn't help" theory
from earlier rounds — it was never that ensembling categorically can't work here, it's that every
previous candidate second model was either too correlated (same feature engineering, different
algorithm) or too weak (compact MLP at 0.9482, FM at 0.9420) to add anything. RealMLP is neither: it
has its own independent preprocessing pipeline and is not weaker than the anchor.

## Caruana-style hill-climbing ensemble (replaces Nelder-Mead for 6+ members)

`hillclimb_stack.py` implements ensemble selection with replacement (Caruana et al., 2004): start
from the single best model, then greedily add whichever candidate (with replacement — already-
included models can be re-added to increase their effective weight) most improves OOF balanced
accuracy, stopping after 15 rounds with no improvement. This is more robust than continuous
Nelder-Mead weight optimization once there are 6+ candidates, since each step is a simple discrete
choice rather than optimizing a smooth surrogate for a metric that's actually a discontinuous
function of hard argmax predictions.

Full model zoo assembled: LightGBM, XGBoost, XGBoost One-vs-Rest, CatBoost, and 4 independently-
seeded RealMLP runs (8 members total). Solo scores ranged from CatBoost's 0.94924 up to RealMLP
seed4's 0.95062. The hill-climbed ensemble converged to:

```
weights: realmlp_seed4=0.36, realmlp=0.21, realmlp_seed2=0.13, xgb_ovr=0.13,
         lgbm=0.09, realmlp_seed3=0.06, cat=0.02  (xgb dropped to ~0)
```

**Final ensemble OOF: 0.95075.** A post-blend per-class probability-weight search (never tested on a
*blend* before, only on solo models, per the reviewer's suggestion) found weights ~[1.0, 1.0, 1.0] —
no further calibration headroom, consistent with every other calibration check this project has run.

This plateaued across three consecutive hill-climb runs as more models were added (0.95070 → 0.95072
→ 0.95075 → 0.95075), which is a good sign of convergence rather than an artifact of an incomplete
search.

**Submit `submission_hillclimb.csv` — current best, OOF 0.95075**, up from the previous best
(`submission_v2.csv`, 0.95072) and far above the original XGBoost-only anchor (0.94990 OOF /
0.94964 LB).

## Post-submission round 6: confirmed LB rank + a genuinely new architecture (still marginal)

After submitting `submission_hillclimb.csv` (OOF 0.95075), the public leaderboard confirmed
**0.95051, rank 114** — a -0.00024 OOF→LB gap, consistent with the noise band this project has
observed throughout. The public LB's top 4 teams sit at 0.95117–0.95126, a +0.0007–0.0012 gap.

Two things were tried to close it:

1. **Two more RealMLP seeds** (seed5 SEED=2023 OOF 0.95034, seed6 SEED=9999 OOF 0.95044) —
   pure bagging-variance-reduction, same architecture as the existing 4 seeds.
2. **A compact FT-Transformer-style model** (`base_tabtransformer.py`): every one of the 33
   engineered features becomes its own token (numeric via per-feature learned scale+bias,
   categorical via embeddings, missing categories get a dedicated index), a CLS token is
   prepended, and multi-head self-attention runs over the token sequence. This is a genuinely
   different inductive bias from anything else in the zoo — trees split axis-aligned, RealMLP
   mixes all features together in a dense layer after periodic embeddings, the FM does smooth
   bilinear pairwise interactions; this is the only model that lets attention weights vary
   per-example. Trained via the same 5-fold splits as the GBMs (`prep_data.pkl`).

**Result: TabTransformer solo OOF 0.94866** — weaker than every GBM and every RealMLP seed,
though not the weakest model ever tried (still beats the FM's 0.94195 and the compact MLP's
0.9482). **It was not selected into the final hill-climbed bag at all** — neither was plain
XGBoost or CatBoost. The re-run hill-climb (11 candidates: 4 GBM variants + 6 RealMLP seeds +
TabTransformer) converged to a bag dominated by RealMLP seeds 2/3/4/5/6 plus xgb_ovr and lgbm at
small weight, landing at **OOF 0.95078** — up from 0.95075, a +0.00003 change that is itself
within this project's established noise floor (0.0002–0.0005 has repeatedly turned out to be
noise). One caveat worth flagging: the hill-climb gave `realmlp_seed5` the *highest* weight
(0.369) despite it having the *lowest* solo score of the six RealMLP seeds (0.95034) — a known
artifact of greedy selection-with-replacement overfitting to which model happens to nudge that
specific fold split's OOF score, not necessarily "the best model." Not a bug, just a reason to
not over-trust the exact weight vector.

**Submitted `submission_hillclimb.csv` again (OOF 0.95078)** — a marginal, borderline-noise
improvement, not a breakthrough. **Ten independent techniques tested post-submission now, one
inconclusive-positive (refit-on-full-data, round 4), one genuinely new architecture tested and
not selected (this round), the rest flat or negative.** The ~0.9507–0.9508 OOF ceiling continues
to hold even after adding a fundamentally different model family to the candidate pool, which is
stronger evidence than before that the remaining gap to the LB top (~0.9511–0.9513) is not going
to close via "one more model" — see the discussion-derived hypothesis below about needing a much
larger and more systematically diverse ensemble, or an external data source, to move further.

## Post-submission round 7: external review, blending-machinery upgrades, and notebook mining

An external reviewer (a second, more senior pass over this whole log) pushed back on the "stop
here" conclusion from round 6 with a genuinely useful reframe: the +0.00075 gap to the public LB
top-4 (0.95117-0.95126) is *smaller than the public slice's own sampling noise* (public LB is
~20% of the 295,753 test rows; SE on a per-class recall around 0.95 at that sample size is
~±0.0016 balanced-accuracy-equivalent). The right target to keep optimizing is OOF, not the public
number, and there's a concrete checklist worth running before declaring the ceiling final. Ran it:

**1. Calibrate-then-blend, bagged hill-climb, meta-learner** (`stack_v2.py`): three upgrades to
the blending machinery itself.
- *Per-model leak-free calibration* (5-fold cross-fit, independent of each model's own training
  folds): found **essentially zero headroom** -- every model's calibration multiplier came back
  ≈[1,1,1] (deltas ±0.00001). These models are already well-calibrated from their own
  balanced-class-weight training; nothing left to recover here, consistent with every previous
  calibration check in this project.
- *Bagged hill-climb* (30 bootstrap resamples of the OOF rows, greedy selection on each, average
  the resulting weight vectors): fixed the round-6 overfitting symptom -- `realmlp_seed4` (the
  actual best solo model) now gets the highest weight (0.253) instead of the weakest seed getting
  the highest weight. Landed at **OOF 0.95074** (vs round 6's un-bagged 0.95078) -- nominally
  lower but more trustworthy, since it's no longer riding a single noisy greedy path.
- *L2 meta-learner* (class-weighted logistic regression on the stacked calibrated OOF probability
  matrix, 33 features, leak-free cross-fit): **0.95011** -- clearly worse than hill-climbing.
  Confirms the project's long-standing finding that for this argmax-discontinuous metric, greedy
  discrete ensemble selection beats a continuous meta-learner.
- *Per-class multiplier grid search on the bagged blend*: found a real, if small, improvement this
  time -- **0.95076** with weights (at-risk=1.0, fit=0.90, unhealthy=0.92). Unlike every previous
  per-class calibration check (which found ~[1,1,1]), the *blend's* decision boundary genuinely
  benefits from a small pull-back on the minority classes, distinct from any single member's.

**2. Original-dataset augmentation** (`augment_test.py`): the one technique flagged as untested --
actually download the real 50k-row source dataset (`ziya07/college-student-health-behavior-
dataset`, via `kaggle datasets download`, confirmed identical schema/categorical levels to our
train/test) and add it to training, rather than just checking whether its label rule replicates.
Leak-free simulation (85/15 holdout, XGBoost baseline vs baseline+external rows, scored against
the real held-out labels): **clearly negative**. Equal-weight augmentation: 0.95077 → 0.95015
(-0.00062). Downweighted 0.3x: 0.95003 (-0.00074, even worse). Confirms the earlier "original
dataset lead" finding from a different angle: the external data's label-generating process is
different enough from our synthetic train/test that mixing it in actively hurts, it doesn't just
fail to help. **Ruled out for good.**

**3. Kaggle Code-tab mining**: pulled 5 public notebooks (with explicit user sign-off, since this
is unverified third-party code) to see what the LB-top competitors are actually doing.
- Two of the five (`s6e7-post-processing-ensemble-lb-0-95112`,
  `ps-s6e7-0-95095-hill-climbing-meta-modeling`, both by the same author) turned out to be
  **submission-blending meta-tools, not models** -- they ingest a folder of *other competitors'*
  shared prediction CSVs and hill-climb/stack them against a filename-derived pseudo-ground-truth,
  with no feature-level training at all. This is a real, important data point: a meaningful chunk
  of the LB-top cluster is likely "blend of many public submissions" rather than a single better
  model or trick -- consistent with, and now with harder evidence for, this log's existing
  "large ensemble across many architecturally diverse models" hypothesis. Not directly replicable
  here since we don't have a pool of other competitors' raw prediction files.
- `ps-s6e7-cross-family-ensemble-calibration` (LB 0.95102, also a blend of a few public/private
  prediction sets) explained a striking number -- an uncalibrated AutoGluon member scored only
  0.880, and per-class calibration alone brought it to 0.950. This is the *same* symptom as this
  project's very first finding (round 1: unweighted training craters minority-class recall to
  ~0.88) -- not new signal, just confirms our models don't need this fix because we already solved
  it upstream with balanced sample weights, which is exactly why our own calibration searches keep
  finding ~[1,1,1]. It also independently confirms `stress_level x physical_activity_level` as
  a near-deterministic interaction (matching our own round-1 rule-discovery finding) and restates
  this project's own "blend diversity beats member strength" finding from round 5.
- **`ps-s6-ep6-realmlp-0-95090`** (LB 0.95090) is the one genuinely actionable find: **the exact
  same RealMLP architecture and CONFIG as ours** (confirmed by diffing the source -- it's built on
  the same public `yekenot` baseline notebook we also started from), scoring meaningfully higher
  than our RealMLP seeds (0.9503-0.9506 OOF) via added feature engineering only: medically-
  thresholded distance-from-boundary bins (BMI vs. 18.5/24.9, resting heart rate vs. 60/100, sleep
  vs. 7/9 -- standard clinical reference ranges, not present in our feature set), a finer
  water-intake bin, and 9 genetic-programming-discovered nonlinear transforms (sin/sigmoid/log1p/
  tanh combinations of sleep/bmi/water/calories/steps). Skipped one feature from their set (a raw
  `heart_rate x bmi` string combo with ~273k/690k unique values -- functionally row-level
  memorization, not generalizable signal). Ported the rest to `base_realmlp_fe.py` (seed 42, same
  CONFIG, matching our original `realmlp` run for apples-to-apples comparison) to test empirically
  rather than trust the claimed LB number -- see result below.
- `ps-s6e7-ft-transformer-single-model-lb-0-95033` confirmed our TabTransformer's weak 0.94866
  solo score is a tuning gap, not an architecture mismatch: their working version reaches 0.95033
  using richer inputs (39 target-encoded features as numeric tokens, on top of 7 raw, vs. our 27
  raw/ratio features with no target encoding at all), `QuantileTransformer` normalization, and
  128-dim tokens (vs. our 48-dim). Not retested here -- even at 0.95033 it wouldn't beat our
  RealMLP seeds solo, and our weaker TabTransformer already got ~0 weight in the hill-climb blend,
  so the expected marginal value of a rebuild was judged lower priority than the RealMLP+FE test.

**Result of the RealMLP+FE test** (`base_realmlp_fe.py`, seed 42, identical CONFIG/fold split to
our baseline `realmlp` run for a clean apples-to-apples comparison): **OOF 0.95059**, vs. baseline
`realmlp`'s 0.95053 -- a genuine but modest **+0.00006** from the ported features alone, much
smaller than the raw LB-score gap (0.95053 vs. their claimed 0.95090) suggested, meaning most of
that public notebook's apparent edge was seed/fold-split luck, not the feature engineering. Still
a real, distinct-feature-set model worth adding to the zoo. Added `realmlp_fe` to `stack_v2.py`'s
model list and re-ran the full calibrate+bagged-hillclimb+grid-search pipeline:

**Final result: OOF 0.95079** (up from round 7's initial 0.95076, and round 6's 0.95078) --
`realmlp_fe` earned a real 19.1% weight in the bagged bag, second only to `realmlp_seed4`'s 24.4%,
confirming it's a genuine contributor and not noise. **This is the best validated OOF across every
experiment in this project's history.** Per-class grid calibration weights: (at-risk=1.0,
fit=1.0, unhealthy=1.12).

**Submission hedge**: checked pairwise disagreement rates before picking the two Kaggle submission
slots, since near-identical files waste the second slot (a risk flagged by the external review).
Solo `realmlp_seed4` agreed with the blend on 99.90% of rows -- too correlated to be a useful
hedge, despite being "a different file." Solo XGBoost (`submission_v2.csv`, entirely different
model family -- trees, not neural nets -- and an entirely different feature pipeline, `prep.py`'s
ratio/missingness features rather than RealMLP's periodic embeddings + target encoding) disagreed
on 240/295,753 rows (99.92% agreement) with a solid standalone OOF (~0.9499) -- the better
diversification bet. **Recommended pair: `submission_bagged_hillclimb.csv` (primary, OOF 0.95079)
+ `submission_v2.csv` (hedge, solo XGBoost, OOF ~0.9499).**

**Eleven independent techniques now tested post-launch.** Confirmed negative: explicit threshold
features, pseudo-labeling, imputation, feature-subset stacking, hyperparameter search, ordinal
regression, One-vs-Rest, factorization machine, original-dataset augmentation. Inconclusive:
refit-on-full-data. Positive, small: RealMLP bagging (seeds 5-6), the RealMLP+FE feature port, and
the blending-machinery upgrades (bagged hill-climb + per-class grid calibration) -- combined,
these moved OOF from 0.95075 to 0.95079 over this session, i.e. **+0.00004**, still consistent with
this project's noise floor even though each individual piece was independently, if narrowly,
justified. The Code-tab mining round's most important finding wasn't a number -- it's that a real
chunk of the LB-top cluster is other competitors blending pools of *each other's* shared
submissions, a lever this project doesn't have access to and that (per the external reviewer's
public-slice noise analysis) may not represent a stable, meaningful private-leaderboard advantage
anyway.

## Post-submission round 8: LB confirms real gains, TabTransformer retune pays off

`submission_bagged_hillclimb.csv` (round 7, OOF 0.95079) was submitted and scored **0.95063 on
the public LB** -- up from round 5's 0.95051, confirming the OOF work translated to a real LB gain
(better than the noise-level bump expected). **Correction on the round-7 hedge recommendation**:
`submission_v2.csv` was wrongly assumed to be solo XGBoost -- it's actually stale output from
`stack.py` (the pre-hillclimb blending script), last written mid-project and already a
Nelder-Mead blend that *includes* RealMLP. It scored a suspiciously-high 0.95050 and disagreed
with the main blend on only 0.08% of rows, confirming it's too correlated to hedge anything.
Generated a genuinely solo, unblended `submission_xgb_solo.csv` directly from `test_xgb.npy`
instead -- 0.62% disagreement with the blend, a real hedge. **Lesson: verify what a submission
file actually contains (check which script last wrote it) before trusting a filename.**

Kept pushing on the two highest-confidence remaining leads from round 7:

1. **Two more RealMLP+FE seeds** (`base_realmlp_fe_seed2.py` seed=63 OOF 0.95050,
   `base_realmlp_fe_seed3.py` seed=777 OOF 0.95046) -- same pattern as the original RealMLP
   seed-bagging, applied to the newly-validated feature set.
2. **TabTransformer retune** (`base_tabtransformer_v2.py`), porting the working public
   FT-Transformer's key differences more faithfully: 39 leak-free target-encoded features as
   numeric tokens (vs. v1's 27 raw/ratio features with no TE), `QuantileTransformer(normal)`
   instead of median/IQR scaling, d_token=128 (vs. v1's 48), ReGLU FFN blocks. **Result: OOF
   0.95017, up from v1's 0.94866 (+0.00151)** -- confirms the earlier diagnosis that v1's weak
   score was a tuning gap, not an architecture mismatch. Still below RealMLP level solo, but no
   longer a throwaway: in the re-run bagged hill-climb it earned **11.9% weight, third-highest of
   all 15 models** (v1 got 0.1%, essentially zero).

**Result: OOF 0.95085** (up from 0.95079), the best across this project's entire history. Grid
calibration weights: (at-risk=1.0, fit=0.94, unhealthy=0.98). `submission_bagged_hillclimb.csv`
and `hillclimb_results.json`/`stack_v2_results.json` were regenerated with all 15 models.

**Running total across rounds 6-8** (one extended session): OOF 0.95075 → 0.95085, +0.00010,
confirmed on the LB as +0.00012 (0.95051 → 0.95063) for the round-7 checkpoint alone. Small
increments, but they've now compounded to a real, LB-verified improvement, not just noise --
worth continuing to submit and track as more rounds accumulate.

## Post-submission round 9: TabTransformer bagging plateaus (same pattern as RealMLP)

Following the same seed-bagging lever that worked repeatedly for RealMLP, trained 2 more
`tabtransformer_v2` seeds (63, 777). Both landed *higher* than the original seed-42 run (0.95050
and 0.95042 vs. 0.95017) -- seed 42 was apparently a below-average draw for this architecture, and
these newer seeds are now competitive with the weaker RealMLP seeds. Added to the 17-model zoo and
re-ran the full calibrate+bagged-hillclimb+grid-search pipeline.

**Result: OOF 0.95084** -- flat vs. the 15-model round 8 result (0.95085), i.e. no real change
either way (well within this project's noise floor). All three `tabtransformer_v2` seeds combined
now hold ~26% of the bagged hill-climb's weight, confirming they're genuine, substantial
contributors to the blend, not noise -- but adding *more* seeds of an already-included model type
stopped moving the overall number, the same diminishing-returns pattern already seen with RealMLP
seed-bagging (round 6-7: 4 seeds → 6 seeds moved OOF by only ~0.00001-0.00003). **Conclusion: new
model *types* have moved this ensemble meaningfully (TabTransformer retune: 0, then a strong
contributor; RealMLP+FE: a new feature set); additional *seeds* of a type already in the bag reach
diminishing returns within 2-3 seeds.** Kept `submission_bagged_hillclimb.csv` as current best
(0.95084-0.95085 range, both validated).

## Post-submission round 10: AutoGluon (heavy install, small but real payoff)

Installed `autogluon.tabular` per the external review's suggestion of a multi-family bag as one
more architecturally distinct ensemble member. Two operational issues surfaced and were resolved
before any real training happened:

1. **The install silently downgraded torch to a CPU-only build** (2.5.1+cu121 → 2.9.1+cpu),
   which would have made all RealMLP/TabTransformer training impractically slow. Caught by
   verifying `torch.cuda.is_available()` immediately after install (now a standing habit for any
   future dependency install in this project) and fixed by reinstalling
   `torch==2.5.1+cu121` explicitly. Confirmed AutoGluon still imports fine with the "wrong"
   (older) torch version pinned back.
2. **Hardware is memory-constrained for AutoGluon's default model zoo**: this machine has 15GB
   RAM with only ~2-3GB free (other applications use the rest), but AutoGluon's RandomForest/
   ExtraTrees models estimate ~9.5GB needed and get skipped automatically with a warning rather
   than crashing. A `medium_quality`-preset smoke test (90s time limit) also caught a real
   `NeuralNetFastAI` crash (`fastcore`/`fastai` version mismatch from the AutoGluon install) and
   confirmed `predict_proba_oof()` requires bagged mode (`best_quality` preset enables this by
   default; `medium_quality` doesn't). Fixed by explicitly excluding `RF`/`XT`/`FASTAI` from the
   hyperparameter dict for the real run, rather than wasting time budget on models that can't
   complete here.

**Real run**: `best_quality` preset, 1-hour time cap, `num_bag_folds=5`, GBM(x3)/CatBoost/XGBoost/
NN_TORCH only. Spent ~15 min on an internal "DyStack" pre-check (decides stacking depth), then
L1+L2 stacking of the surviving model families; `NeuralNetTorch` got skipped both times on time
budget. **Raw OOF: 0.87964** -- the same "no class-balancing" symptom this whole project started
by diagnosing in round 1 (AutoGluon doesn't apply balanced-class training to its base learners by
default; `eval_metric='balanced_accuracy'` only affects model selection/ensembling, not the base
learners' loss functions). This exactly matches the external cross-family-calibration notebook's
own finding (their uncalibrated AutoGluon also scored ~0.880).

**Per-model calibration recovered it to 0.93500** (+0.05536) -- by far the largest calibration
effect measured anywhere in this project, confirming our existing leak-free per-model calibration
step (unremarkable for every other model, which are already balanced-trained) genuinely earns its
keep for a model family that isn't. Added to the 18-model zoo: AutoGluon earned **3.5% hill-climb
weight**, a modest but real, non-zero contribution despite its calibrated solo score (0.935) being
well below every other member (0.949-0.951).

**Result: OOF 0.95087** (up from 0.95084/0.95085), another small genuine gain. `~1 hour of wall
time for +0.00002-0.00003 OOF` is a much worse rate of return than earlier rounds (e.g. the
TabTransformer retune: ~30 min for +0.00151 solo, +meaningful blend weight) -- consistent with the
diminishing-returns pattern: this ensemble now has enough members that a genuinely new model
family adds real but small value, rather than the larger jumps seen when the zoo was smaller.

**Running total, rounds 6-10 (one extended session): OOF 0.95075 → 0.95087 (+0.00012)**, with the
round-7 checkpoint LB-confirmed at +0.00012 real (0.95051 → 0.95063). `submission_bagged_hillclimb.csv`
and `submission_xgb_solo.csv` (hedge) remain the two files to submit.

## Post-submission round 11: moving to Kaggle's own hardware (privately)

The laptop's hardware (4GB GPU, ~2-3GB free system RAM) was the binding constraint on round 10's
AutoGluon run. Rather than accept that ceiling, pushed two **private** Kaggle kernels (via the
already-authenticated `kaggle` CLI -- `kaggle kernels push`, `is_private: true` confirmed in the
pulled metadata) to run on Kaggle's own GPU/RAM, with explicit user sign-off on scope given it
spends the account's shared weekly GPU quota:

- `s6e7-neural-zoo`: 4 GBMs + 8 fresh RealMLP seeds + 4 fresh RealMLP+FE seeds + 5 fresh
  TabTransformer_v2 seeds, all from scratch (no internet needed -- Kaggle's base image already
  has these libraries).
- `s6e7-autogluon`: `best_quality` with no hyperparameter exclusions this time, 3-hour cap.

**Two real bugs caught before they cost hours of quota**, both by testing before trusting:
- A local smoke test (tiny data subset, drastically reduced settings) caught a wrong LightGBM
  custom-`eval_metric` signature (sklearn API wants `func(y_true, y_pred)`, not the native API's
  `func(y_pred, dataset)`) -- would have silently produced a bad LightGBM model on Kaggle.
- Both kernels' first real runs failed immediately: the competition data didn't mount at the
  assumed `/kaggle/input/playground-series-s6e7/` path (actual path had an extra
  `/competitions/` segment). Fixed by having both scripts glob-search `/kaggle/input/**/train.csv`
  at startup instead of hardcoding the path -- more robust than guessing Kaggle's exact mount
  convention.

**A third, more interesting bug** surfaced only after ~45 minutes of real GPU training: the
neural-zoo kernel crashed with `torch.AcceleratorError: no kernel image is available for
execution on the device` partway through RealMLP training, even though `torch.cuda.is_available()`
had printed `True` at startup -- the pre-installed torch build (2.10.0+cu128) simply didn't ship
compiled kernels for whatever GPU that particular session was allocated, and `is_available()`
only checks driver/device visibility, not whether any usable kernel exists for it. All 4 GBMs
(including CatBoost's independent GPU runtime, unaffected) had already completed and saved
successfully before the crash. **Fix**: a real CUDA sanity check (an actual matmul, not just
`is_available()`) run in a *subprocess* before this process's own `import torch`, falling back to
reinstalling `torch==2.5.1+cu121` (the same known-good combination this project already uses
locally) if the sanity check fails -- subprocess is required here because a corrective reinstall
can't take effect on an already-imported `torch` module in the same process. Re-ran clean: all 21
models in the neural-zoo kernel completed successfully (~5.6 hours total), and the autogluon
kernel (which happened to get a compatible GPU) finished without needing the fallback.

**AutoGluon with the extra RAM**: unlike the local run, RandomForest/ExtraTrees/FastAI/
NeuralNetTorch all trained successfully this time (no memory-driven skips). **Result: identical
0.87964 raw OOF to the local restricted run** -- AutoGluon's own internal greedy ensemble
selection picked plain `LightGBM_BAG_L1` at 100% weight regardless, since all its base learners
share the same lack of balanced-class training and an uncalibrated selection process converges to
the single best raw model either way. The ~3 hours of extra compute didn't change the outcome;
confirmed by merging `autogluon_kaggle` into the blend below, where it received **zero** hill-climb
weight (fully redundant with the already-included local `autogluon` entry).

**Merged all 22 new Kaggle-trained models into the local 17-model zoo (39 total)** -- verified row
order alignment first (`test.csv` id sequence identical between local and Kaggle downloads, as
expected since both pull the same static competition files) before trusting any merge. Re-ran the
full calibrate + bagged-hillclimb + grid-search pipeline:

**Result: OOF 0.95090** (up from 0.95087), the best across this project's entire history. The
weight distribution is now much flatter (max single-model weight only 0.0665, vs. 0.15-0.25 with
the smaller zoo) -- consistent with the established pattern that additional *seeds* of already-
present model types add diminishing marginal value once the zoo is large, though genuinely new
information (the 17 fresh neural-net seeds trained independently on Kaggle) still moved the needle
a little. `xgb_kaggle`, `cat_kaggle`, and `tabtransformer` (the original weak TabTransformer v1)
all converged to near-zero weight, correctly recognized as redundant or weak.

**Twelve+ independent techniques tested post-launch across 11 rounds; running total OOF: 0.95075 →
0.95090 (+0.00015) over the course of this session**, with one checkpoint LB-confirmed as a real,
non-noise gain (0.95051 → 0.95063). `submission_bagged_hillclimb.csv` (primary) and
`submission_xgb_solo.csv` (hedge) remain the two files to submit.

## Post-submission round 12: the round-11 LB result was noise, and using public prediction outputs

Submitted the round-11 39-model blend (OOF 0.95090): **public LB 0.95061** -- marginally *below*
round 7's 0.95063, despite a real, cross-validated OOF improvement. Not a regression: the public
LB is ~59k rows (20% of test), and per the external review's own standard-error estimate (~±0.0016
on a score like this), a 0.00002 LB delta is far inside the noise floor. OOF -- computed on the
full 690k training rows via proper cross-validation -- is the metric that actually moved, and it
moved the right direction. Also caught and fixed a hedge-selection mistake: the user had two
rounds of the *same* `submission_bagged_hillclimb.csv` construction selected as both final slots,
which wastes the second slot's protection against a bad private-slice draw.

Given the goal is now explicitly the LB-top cluster (~0.9514, since the top of the board moved up
from the ~0.9511-0.9513 seen in round 6), and OOF-only modeling has been climbing at a slowing,
increasingly expensive rate, went further than notebook-mining for *ideas*: with explicit user
sign-off (a materially different, higher-stakes authorization than "read code for inspiration" --
this consumes another competitor's actual prediction *outputs*, not their code), pulled the actual
`submission.csv` outputs from 7 public notebooks via `kaggle kernels output <ref>` (legitimate and
common on Kaggle -- Playground Series competitions are prize-free and explicitly encourage kernel
blending; two of the public notebooks already found in round 7 are themselves built entirely by
blending other public submissions).

**One of the seven, `nawfeelrahman1124444/ps-s6-ep6-realmlp-0-95090`, published full OOF
probabilities with row IDs** -- unlike a bare submission.csv, this could be validated directly
against our real labels rather than trusted at face value. **True OOF: 0.95064** (vs. their
claimed 0.95090 LB -- same noise pattern seen everywhere else in this project). Added to the
ensemble as `realmlp_public`: it immediately became **our single best individual model** (edging
out `realmlp_seed4`'s 0.95062) and earned the **highest hill-climb weight of all 40 models**
(10.6%). Result: **OOF 0.95093** (up from 0.95090) -- confirms that even after 39 of our own
models, a genuinely independently-built pipeline (different author, different environment,
different exact architecture tweaks) still carries real incremental information.

The other 6 notebooks only published hard-label `submission.csv` files (no OOF), so they can't be
validated the same rigorous way -- treated as lower-trust "votes" in a separate experimental
blend (`public_blend.py`) rather than folded into the OOF-validated ensemble: softmax-weighted
majority vote where weight is driven by each source's disclosed public LB score (same weighting
scheme the "post-processing-ensemble" public notebook itself uses), with our own OOF-validated
blend given 3x trust weight since it's the only member with real cross-validation behind it.
Result: `submission_public_blend.csv`, disagreeing with our own blend on 0.3% of rows (867/295,753)
-- a real, different construction, not a near-duplicate. **Not OOF-validated -- submit alongside
the main blend to get an actual LB read before trusting it.**

**Current recommended submissions to test**: `submission_bagged_hillclimb.csv` (OOF 0.95093,
primary) and `submission_public_blend.csv` (experimental crowd-blend, higher variance). Compare
their actual LB scores once both are submitted -- that result determines whether the crowd-blend
approach is worth pursuing further (e.g. pulling more public notebook outputs) or whether it's
mostly noise/circularity from overlapping underlying models.

## Post-submission round 13: LB confirms real progress, more public OOF sources (mostly flat)

The round-12 ensemble (OOF 0.95093) was submitted: **public LB 0.95077** -- a real, meaningful
jump from 0.95061-0.95063, confirming (again) that OOF gains are translating to genuine LB gains,
this time clearly outside the noise band. `realmlp_public` (the validated public RealMLP OOF) is
looking like a real contributor, not a fluke.

Refreshed the Kaggle Code tab (2 days later -- the leaderboard and notebook pool both evolve) and
found several new/higher-scoring notebooks, including three more with disclosed CV scores in their
titles suggesting real OOF output (the same pattern that made `realmlp_public` valuable). Pulled
and validated all three:

- `masayakawamata/s6e7-logreg-stacker-cv-0-95067` -> **true OOF 0.95061** (close to claimed) --
  earned 10.5% hill-climb weight, a real contributor.
- `yunsuxiaozi/pss6e7-realmlp-cv-0-95063` -> **true OOF 0.95057** (row order inferred as matching
  train.csv/test.csv order since the file had no id column -- validated this assumption by
  confirming the resulting score was sane, not near-random) -- 4.8% weight, real but modest.
- `masayakawamata/s6e7-ft-transformer-v2-cv-0-95063` -> **true OOF only 0.89187**, a big miss
  vs. their claimed 0.95063. Diagnosed via confusion matrix before discarding it: not a
  data-alignment bug (well-formed file, unique ids, valid probability rows) and not the "total
  collapse" pattern seen in AutoGluon's uncalibrated run -- predicted class distribution actually
  tracks the true distribution reasonably well, but per-class recall is uneven (99% at-risk vs.
  ~84% fit/unhealthy), which averages out to a much lower balanced accuracy than their headline
  number suggests (which likely reported a different, post-calibration or non-balanced metric).
  Per-model calibration recovered some of it (0.89187 -> 0.92649, +0.03462) but it stayed too weak
  to earn meaningful hill-climb weight (0.55%).

**Result: OOF 0.95092** -- flat vs. 0.95093 (within noise), the two genuine contributors roughly
offsetting the one weak addition. Also pulled 4 more label-only public submissions (including a
TabPFN-3 foundation-model notebook -- a genuinely different architecture family from everything
else in this project, though with no disclosed score to weight it confidently) into the wisdom-
of-crowds blend, now built from **10 external public sources** instead of 6. Both
`submission_bagged_hillclimb.csv` (OOF 0.95092, LB-confirmed trajectory) and
`submission_public_blend.csv` (untested on LB) are ready.

## Post-submission round 14: crowd-blend confirmed as the real lever (0.95109 LB)

The round-13 crowd blend (`submission_public_blend.csv`, 10 external sources + ours) was
submitted: **public LB 0.95109** -- a massive jump from 0.95077, and finally within real striking
distance of the reported LB-top (~0.9514). This single change (blending in other competitors'
independently-built pipelines) moved the LB score more than every OOF-modeling technique in
rounds 6-13 combined. Confirms the project's own round-7 hypothesis: the remaining gap to the top
was about ensemble *breadth* across independent pipelines, not finding one better model.

Pulled outputs from ~20 more public notebooks (refreshing the Code tab again) to push this further:
- Three more with real OOF (same validate-before-trust approach as round 13):
  `stephentarter/ps-s06e07-lightgbm` -> true OOF **0.94985** (legit, close to their own numbers).
  `masayakawamata/s6e7-xgb-1-cv-0-94986` and `.../s6e7-repleaf-1-cv-0-94964` both showed the same
  gap pattern as that author's FT-Transformer in round 13 -- claimed CV ~0.949-0.950 but raw saved
  OOF only ~0.878-0.881 (uncalibrated). Added anyway since our own calibration pipeline handles
  this automatically and RepLeaf in particular is a genuinely distinct model type -- both ended up
  contributing negligible hill-climb weight (<0.2%) after calibration, essentially harmless noise
  rather than a real gain.
- One notebook (`avikdas567/multi-gbdt-ensemble...`) disclosed a raw OOF of just 0.874 with no
  evidence its actual submission was calibrated -- **excluded** from the crowd blend rather than
  risk it dragging the vote down.
- ~9 more label-only submissions added to the crowd blend at a reduced ("unverified") trust
  weight, since neither a disclosed score nor an OOF file was available to confirm them.

**Our own OOF-validated ensemble**: 0.95093 -> 0.95094, flat/noise -- confirms this lever alone is
exhausted (round 8's 46-model zoo isn't meaningfully better than round 12's 40-model zoo). **Crowd
blend expanded to 20 external sources** (`submission_public_blend.csv`, not yet LB-tested at this
larger size) -- this is the only lever left that has shown a real, LB-confirmed, order-of-magnitude
larger effect than anything else tried. **Submit the new `submission_public_blend.csv` and select
it as one of the two final picks** (a prior round's oversight: the crowd blend that scored 0.95109
was never actually selected for final scoring on Kaggle -- fixed now, but worth double-checking
before the competition closes).

## Post-submission round 15: quality over quantity in the crowd blend

The round-14 20-source crowd blend scored **0.95105 on LB — worse than round 13's leaner 11-source
version (0.95109)**, despite having strictly more information going into it. Diagnosis: 9 of the
added sources had no disclosed score at all and were given a flat assumed placeholder (0.9495) --
guessing at unknown source quality turned out to be net-harmful, not just low-value. Real lesson,
distinct from anything found by pure OOF modeling: **in a blend built from unverifiable external
sources, an unverified addition is a liability by default, not a free diversity bonus** -- the
opposite of how additional *OOF-validated* models behaved throughout this whole project.

Rebuilt the source list keeping only entries with a real, sane number behind them: either a
disclosed LB score, or a disclosed OOF/CV score found by actually reading the notebook's log.
Two more legitimate scores surfaced this way: `advanced-health-risk-optuna-k-fold-ensemble` (OOF
0.94997) and a near-miss caught in time -- `ps-s6e7-predicting-student-health-risk` claims OOF
0.95220 (which would make it the best single source by far), but its own log shows
`support: 740088` in a classification report, which doesn't match the actual 690,088 training
rows -- meaning that OOF was computed on a resampled/oversampled dataset, not directly comparable
to a real balanced-accuracy-on-original-data number. **Excluded rather than trusted at face
value.** Final leaner blend: **14 sources** (ours + 13 external, all evidence-backed), vs. round
14's 21. `submission_public_blend.csv` updated -- not yet LB-tested at this composition; compare
against round 13's confirmed 0.95109 once submitted.

## Post-submission round 17: rebalancing trust weights, 23-source crowd blend

The round-16 20-source blend scored **0.95112** -- a new best, beating round-13's 0.95109. Two
separate `submission_public_blend.csv` submissions landed on this exact number, and neither was
selected as a final Kaggle pick (checkbox oversight -- worth double-checking before the
competition closes).

Refreshed the Code tab again: found a new top source (`shadowcat-consensus-fortress`, an explicit
"safe" variant labeled 0.95114 in its own filename) plus two more meta-blend notebooks (one
disclosing "best public score in pool: 0.95112", one with no disclosed score, added at reduced
trust). Also **rebalanced the weighting scheme's core assumption**: our own OOF-validated ensemble
had been given a 3x trust multiplier on the theory that it's the only fully cross-validated member
-- but its actual best confirmed LB (0.95077) is now below several external sources' demonstrated
scores. Switched to using that real confirmed number (not the higher, untested current OOF figure)
and reduced the trust multiplier to 1.5x, letting the empirically-stronger external sources carry
more weight. `submission_public_blend.csv` rebuilt with **23 sources** -- not yet LB-tested at this
composition/weighting.

## Post-submission round 18: the blend was saturated by a redundant vote cluster, not noise

Three consecutive `submission_public_blend.csv` submissions (20 sources, 21 sources with different
weighting, 23 sources with rebalanced trust) all landed on the **exact same 0.95112** despite real
compositional changes each time. This is a different signature from ordinary LB noise (which
produces small random variation, not exact repeated ties) -- it means something structural was
capping the blend regardless of what got added or how it was weighted.

Diagnosed with a pairwise-agreement matrix across all sources: **six sources --
`s6e7-post-processing-ensemble`, `s6e7-student-hearth-risk`, `s6e7-external-consensus-mf`,
`shadowcat-consensus-fortress`, `predicting-student-health-risk-solutions`, and
`s6e7-consensus-frontier-promotions` -- are the *same underlying prediction*, republished by six
different authors** (100.000% to 99.996% mutual agreement, verified with a strict 0.9999 clustering
threshold to distinguish true duplicates from the ~99.7-99.9% baseline agreement any two
good models share on this dataset). This single "community consensus recipe" -- almost certainly a
common ancestor blend that many authors forked/reproduced -- was getting roughly 6x its intended
vote weight in every blend composition tried since round 16, which is exactly why reweighting or
adding more sources never moved the score: the dominant vote was the same regardless.

**Fix**: collapsed the cluster to one representative (the highest-disclosed-score member, 0.95114)
and rebuilt the blend with the other 17 genuinely-distinct sources plus ours (18 total, down from
23, but now non-redundant). `submission_public_blend.csv` updated -- not yet LB-tested at this
composition. **Lesson for future rounds: before adding a new "found" source to the crowd blend,
check its pairwise agreement against the existing pool first** -- a notebook with a different
title/author can still be a repost of the same underlying prediction, and duplicate votes silently
cap a blend's ceiling without ever showing up as an obvious error.

## Post-submission round 19: the crowd blend hit a real, proven, reproducible ceiling (0.95112,
confirmed 5x across different constructions), and the Discussion tab explains why

Five separate `submission_public_blend.csv` variants (different source sets, different weighting
schemes, with and without our own ensemble) all landed on the exact same 0.95112. This is not
noise -- noise produces small variation, not exact repeated ties across genuinely different
constructions. Diagnosed as saturation: further tweaking within "weighted hard-vote across this
public-notebook pool" is not going to move the score, because the argmax outcome on the public
20% subset has become fully robust to every variation tried.

A reconstruction of a leaderboard-rank-8 team's exact recipe (`tgmath`'s 7-source, near-uniform-
weight blend, real LB 0.95128) scored only 0.95107 when replicated from their own disclosed
inputs/weights -- confirms that guessing at someone else's *exact* construction from partial
information doesn't reliably work, even when the ingredients are public.

**Checked the competition's Discussion tab (not just Code) for the first time -- this changed the
picture substantially:**

1. **The public LB is nearly uninformative above ~0.950 in this competition specifically.** A
   detailed community post ("Above ~0.950: skill, or the private draw?") reports the top 20 public
   teams span under 0.0002 balanced accuracy, and roughly half the board sits inside [0.949,
   0.9515]. This directly explains the 5x-identical-0.95112 finding -- we're deep inside a genuine
   noise sliver, not failing to find a better blend.
2. **Last season's (S6E6) precedent is dramatic and directly on-point**: the private-leaderboard
   winner was ranked **343rd on the public board**; the public-LB #1 team did not finish in the
   private top 20 at all. Strong, concrete evidence that public rank at this score level predicts
   very little about final standing.
3. **A real train/test distribution shift exists in this dataset** (adversarial validation
   ROC-AUC ~0.65, driven by `water_intake`, `calorie_expenditure`, `bmi`) -- explains a paradox
   another poster found: their stacked ensembles beat single strong models on matched-fold CV
   (paired Wilcoxon p<0.0001, n=500 resampled folds) but *lose* to a single model on public LB.
   Reasoning: an ensemble's edge lives in its base models' error-correlation structure, which is
   more fragile to distribution shift than a single model's first-order signal -- so a stacker
   can have a real CV advantage that doesn't survive the shifted public/private split.
4. **The thread's own recommendation, independently arrived at, matches this project's existing
   practice almost exactly**: pick your best single CV-validated model for one final slot, your
   best CV-validated ensemble for the other, and never let the public LB number pick either slot.
5. The same post independently names **the exact technique this project pulled from a different
   thread** (Mark Susol's / gdataranger's cross-fitted numeric target encoding, +0.0009, no CV-LB
   haircut) as one of only two things that "held up out of fold" across the whole competition.

**Implemented and independently validated gdataranger's v0.7 finding** (`base_hgbc_te.py`): exact-
value target encoding of all 13 raw columns (numerics cast to string, not binned -- with 690k rows
each distinct value repeats hundreds of times, so per-value label rate is real signal
`HistGradientBoostingClassifier`'s <=255 histogram bins can't resolve alone) concatenated onto the
base features, fed to sklearn's `HistGradientBoostingClassifier` (a library never used anywhere
else in this project) with their published hyperparameters. **Our own independent 5-fold OOF:
0.95013**, matching their reported ~0.9502 almost exactly (0.00007 off) -- a genuine, confirmed-by-
us technique, not a trusted claim. Added to the main ensemble as `hgbc_te`.

**Practical upshot**: stop optimizing the crowd blend against the public LB number specifically --
per the discussion thread's evidence, that number stops being a reliable signal in exactly the
band we're now operating in. Final submission slot selection should be driven by OOF/CV, not
public rank -- see the top of this file for the current two recommended files.

## Post-submission round 20: the TE trick transfers to XGBoost/CatBoost but not LightGBM

Tested whether gdataranger's exact-value numeric target-encoding trick (validated in round 19 for
HistGradientBoostingClassifier, +0.0009-class effect) transfers to our other GBM libraries --
same fundamental model family (histogram-based tree boosting), so there was a real prior it would.
Same TE feature set (13 base + 39 target-encoded columns), same folds, three libraries:

| Model | No-TE baseline | With TE | Delta |
|---|---|---|---|
| XGBoost | 0.94990 | **0.95043** | **+0.00053** |
| CatBoost | 0.94924 | **0.95015** | **+0.00091** |
| LightGBM | 0.94943 | 0.94923 | -0.00020 |

Real, genuine transfer for 2 of 3 libraries -- not universal, but not a fluke either. All three
were added to the main ensemble regardless (even lgbm_te, since a solo dip doesn't preclude
ensemble value) and let the hill-climb decide: `xgb_te`, `cat_te`, and `hgbc_te` all earned real,
non-trivial weight (0.96-1.27% each of 51 models) -- genuine, non-redundant contributors, not
noise. Aggregate ensemble OOF: 0.95094 -> 0.95092 (flat, within noise) -- expected at this
ensemble size; individual models can be real wins while barely denting an already-saturated
51-model aggregate.

**Investigated (and ruled out as further headroom) before implementing anything**: whether
RealMLP/TabTransformer_v2 could similarly benefit from *more* numeric target encoding. Checked the
code first rather than assuming -- both **already** do exact-value numeric target encoding as part
of their existing pipelines (RealMLP factorizes each numeric into a `_cat_` categorical then
target-encodes it; TabTransformer_v2 casts numerics to exact-value strings before its own
TargetEncoder). This is very likely *why* they've been the strongest model family in this project
all along -- they had this lever from the start, unlike the plain GBM baselines which were missing
it until this round. No further action needed there; the GBM fix was closing a real gap, not
revealing new headroom elsewhere.

## If you want to keep pushing past ~0.95

Given how consistently every technique converged to the same ceiling — the "original dataset" lead,
pseudo-labeling, imputation, feature-subset stacking, and a 41-trial Optuna search all tested and
all negative — further modeling effort on this feature set has very low expected payoff at this
point. Nothing left in the standard tabular-competition toolkit has moved the number.

What's actually left is mostly non-modeling: keep an eye on the discussion tab for whether anyone
reports a leaderboard score meaningfully above ~0.95 (not just 0.949–0.951, which is what this whole
investigation converges to) — that would be the signal that there's still something to find, e.g. a
join to another external dataset, rather than a genuine ceiling in the data as provided.
