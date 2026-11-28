# Bobathon ESILV – Probabl × IBM · Team **mobutu**

> **Predicting the unbiased ("true") OFF MDS-UPDRS motor score of Parkinson's patients**
> Team: Grégory **Anamoutou** · Solal **Pieri** · Cyprien **Siauve**

| | |
|---|---|
| **Final rank** | **3rd** on the private leaderboard |
| **Private RMSE** (official, ≈ 70 % of test) | **2.003** |
| Public RMSE | 2.264 |
| Dummy baseline (predict the mean) | 16.57 private → our model removes **88 %** of the error |
| Final model | `TrajectoryRegressor`, a single scikit-learn estimator (rater-bias correction + pharmacodynamic model + Bayesian patient trajectories + gradient-boosting ensemble) |
| Code | `bob_pipeline.py`, written in **IBM Bob** on 14 October 2026, evaluated with **skore** |
| Skore Hub report | [`bob_06_final`](https://skore.probabl.ai/mobutu/bobathon-esilv/estimators/82325) |

---

## Table of contents

1. [The problem in one page](#1-the-problem-in-one-page)
2. [Quick start: reproduce our submission](#2-quick-start-reproduce-our-submission)
3. [How the code was built with Bob (14 October)](#3-how-the-code-was-built-with-bob-14-october)
4. [The method, block by block](#4-the-method-block-by-block)
5. [What makes the model original](#5-what-makes-the-model-original)
6. [Results](#6-results)
7. [Engineering notes: runtime, determinism, safety checks](#7-engineering-notes)
8. [Workbook questions: Day 1](#8-workbook-questions-day-1)
9. [Workbook questions: Day 2](#9-workbook-questions-day-2)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Appendix: files, links, fingerprints](#11-appendix)

**Reading guide.** For the whole picture in five minutes, read §1 (the problem), §4.1 (the pipeline diagram), §5 (originality) and §6 (results). To run the code, see §2. To find your way in `bob_pipeline.py`, see the code map in §4.9.

---

## 1. The problem in one page

**Clinical context.** Parkinson's motor severity is scored with the MDS-UPDRS motor part (0 = normal, 132 = most severe). Patients on levodopa alternate between an **ON** state (drug working, symptoms relieved) and an **OFF** state (drug worn off). The OFF score is the useful marker of disease severity, but the score measured in clinic is biased:

1. **the rater**: each clinician scores a little higher or lower than the others;
2. **drug timing**: an "OFF" exam done too soon after the last dose still carries some drug effect, and an ON score depends on how long after intake it was measured;
3. **missing exams**: OFF exams are uncomfortable and often skipped, so many visits only have an ON score.

**Task.** For every visit, predict `target`, the *true OFF* score with these biases removed. Metric: **RMSE** over visits (lower is better).

**Data.** 44,590 training visits from 5,576 patients and 11,013 test visits from 1,395 **other** patients (no overlap). Each row is one visit:

| Column | Meaning |
|---|---|
| `Index`, `patient_id` | identifiers (visit, patient) |
| `cohort`, `sexM`, `gene` | patient description (2 cohorts, sex, genetic mutation) |
| `age_at_diagnosis`, `age` | ages in years; `age − age_at_diagnosis` = disease duration |
| `ledd` | levodopa-equivalent daily dose (mg) |
| `on`, `off` | measured ON / OFF scores |
| `time_since_intake_on`, `time_since_intake_off` | hours between the last dose and each exam |
| `rater_id` | the clinician who scored the visit (50 raters) |

**Three traps** shaped every design choice:

- **Patients, not rows.** A patient has 4 to 12 visits. A random row split puts the same patient in train and validation, and the score looks better than it really is. We always validate with `GroupKFold` on `patient_id`.
- **Missing values are information.** Only 27.9 % of visits have both ON and OFF, 42.4 % have ON only and 29.6 % have OFF only. *Why* a value is missing tells us something about the patient.
- **Measured OFF is not the target.** It correlates at r = 0.87 with `target`, but sits 5.4 points below it on average. Used directly as a prediction, it gives RMSE 10.2.

---

## 2. Quick start: reproduce our submission

### Requirements

Python ≥ 3.12 with the lab environment. Tested with:

| numpy | pandas | scikit-learn | scipy | joblib | skore |
|---|---|---|---|---|---|
| 2.5.3 | 3.0.6 | 1.9.1 | 1.18.1 | 1.6.0 | 0.26.0 |

### Folder layout

The script locates the data relative to its own position (`ROOT = parent of the script's folder`):

```
<repo root>/
├── data/
│   ├── X_train.csv  y_train.csv  X_test.csv  sample_submission.csv
├── scripts/
│   └── bob_pipeline.py        ← put the file here
└── .skore                     ← only needed for the Skore Hub upload
```

### Commands

```bash
# Kaggle file only (what we used to reproduce the submission)
python scripts/bob_pipeline.py --no-cv --no-skore

# Full run: 5-fold grouped CV + skore EstimatorReport on Skore Hub + Kaggle file
python scripts/bob_pipeline.py
```

| Option | Effect |
|---|---|
| *(none)* | 1. load and check data → 3. GroupKFold(5) CV → 4. skore report (fold 1) pushed to Skore Hub → 5. submission CSV |
| `--no-cv` | skips step 3 (the CV does not influence the CSV) |
| `--no-skore` | skips step 4 (avoids pushing a second report under the same key) |

*Step numbers are the ones the script prints in its log (it has no step 2).*

**Output:** `submissions/bob_06_final.csv` (`Index,target`, 11,013 rows, predictions clipped to [0, 132]).

**Runtime (original laptop).** Fitting the model on one training fold (35,672 visits) took **840 s**, and predicting 8,918 visits took **48 s**. The submission step fits on all 44,590 visits, so expect roughly 15 to 20 minutes.

### Reproducibility check (done on 15 October 2026)

| Machine | Result vs. the file submitted on Kaggle |
|---|---|
| Original Windows laptop (same `.venv`) | max \|difference\| = **3.6 × 10⁻¹⁴**, 84.85 % of values bit-identical, mean 36.756, max 96.630 → **reproduction validated** |
| Another laptop (macOS arm64, Python 3.13, same library versions) | correlation 0.99998, mean \|difference\| 0.07, 99.6 % of visits within 0.5 point → same model, small floating-point drift across platforms |
| Fold-1 refit by `lab_answers.py` (16 October, original laptop) | RMSE **2.0928**, identical to the Skore Hub report (2.09) |

---

## 3. How the code was built with Bob (14 October)

The whole pipeline lives in **one evolving file**, `scripts/bob_pipeline.py`. **IBM Bob** (IDE, Agent mode) wrote it during the second lab session, one component per step, in two conversations. Both are exported in [`bob_history/`](bob_history/), with the Skore Hub API key masked.

| Time | `RUN_NAME` | What Bob added | Skore Hub (fold 1) | Kaggle private / public |
|---|---|---|---|---|
| 08:07 | `bob_01_base` | skeleton: data loading and checks, `TrajectoryRegressor` (one gradient-boosting model on the raw columns), GroupKFold CV, skore report, Kaggle CSV | not evaluated separately | – |
| 08:22 | `bob_02_states` | rater-bias correction + treatment-response model: per-patient estimate of drug efficacy *E* and onset time *τ* | RMSE **6.97** | – |
| 08:58 | `bob_03_traj` | patient trajectory features + patient-level smoothing of predictions | RMSE **2.24** | 2.132 / 2.258 |
| 09:16 | `bob_04_bayes` | Bayesian "line" model of each patient's true OFF (then rewritten with vectorised numpy for speed) | not evaluated separately | – |
| 09:44 | `bob_05_two_et` | second stochastic estimate (Z2), boosting hyper-parameters, ExtraTrees + blend | not evaluated separately | – |
| 09:53 | `bob_06_final` | second-pass refinement of the rater factors inside `fit` | RMSE **2.09** | **2.003 / 2.264** |

Steps 1, 4 and 5 were coded and checked (lab setup tests and syntax checks run by Bob), but not scored on their own for lack of time. The team ran each version in **Bob IDE's integrated terminal** with the command Bob gave (`.venv\Scripts\python.exe scripts/bob_pipeline.py`) instead of asking the agent to run it. Every action the agent performs (running a command, reading its output) consumes tokens, and therefore the team's limited **Bob Coins**. Since a full run lasts several minutes and prints long logs, running it by hand in Bob's own terminal kept the execution inside Bob while saving those coins for writing code. The `bob_06_final` report was pushed to Skore Hub at 10:30, and its URL is in the Kaggle description of the selected submission.

**What Bob did in practice:**

- **Wrote the file** (`write_file`) and **edited it with targeted diffs** (`apply_diff`, `insert_content`, plus PowerShell edits when a diff was too large to match).
- **Picked up its own code** at the start of the second conversation by reading the whole file before changing it.
- **Ran checks itself:** the lab's setup tests (`pytest tests/test_setup.py`) at the start of each task, and a syntax check (`ast.parse`) after its last edits.
- **Made the Bayesian block usable.** The first version used nested Python loops and was estimated at hours per fold; Bob rewrote it as vectorised numpy with batched process parallelism.

---

## 4. The method, block by block

### 4.1 Overview

```
 raw visit table (X)
        │
        ▼
 ┌──────────────────────┐   learned in fit() from training targets only
 │ A. RaterCorrector    │── one multiplicative factor per clinician (≥ 30 visits)
 └──────────────────────┘   on, off ← score / factor
        │
        ▼
 ┌──────────────────────┐   per patient, no target used
 │ B. Treatment-response│── posterior over (E, τ) → latent true-OFF per visit (x)
 └──────────────────────┘
        │
        ▼
 ┌──────────────────────┐   per patient, no target used
 │ C. Trajectory        │── 76 features: history, trends, monotone curves of x
 └──────────────────────┘
        │
        ▼
 ┌──────────────────────┐   per patient, no target used
 │ E. Bayesian line     │── 27 features: posterior of a + b·time line, 256 draws
 └──────────────────────┘
        │  + 7 derived features, refined rater factors (2nd pass in fit)
        ▼
 ┌──────────────────────┐
 │ 5 × HistGradientBoost│── mean × 0.6
 │ 1 × ExtraTrees       │── × 0.4
 └──────────────────────┘
        │
        ▼
 ┌──────────────────────┐
 │ D. Patient smoothing │── 0.2·p + 0.8·(cubic fit of p over disease time), non-decreasing
 └──────────────────────┘
        │
        ▼
 prediction clipped to [0, 132]
```

Everything is wrapped in **one scikit-learn estimator**, `TrajectoryRegressor(RegressorMixin, BaseEstimator)`. It takes the raw columns, so `skore.EstimatorReport`, `clone`, `GroupKFold` and Kaggle prediction all handle it like any other model. Every quantity learned from `target` (rater factors, tree ensembles) is learned inside `fit`, on the training fold only. Section 4.9 gives the line where each block starts in the file.

### 4.2 Data loading and sanity checks (`load_data`)

- merges `X_train` and `y_train` on `Index` and **asserts** there is no missing target;
- forces numeric dtypes and turns any negative `on`, `off` or `ledd` into NaN;
- **asserts** `Index` is unique and **no test patient appears in train**;
- at the end, **asserts** that the submission has exactly the `sample_submission` indices, only finite values and values in [0, 132].

### 4.3 Block A: rater-bias correction (`RaterCorrector`)

**Idea.** A clinician who scores "hard" multiplies every score by roughly the same factor. We estimate one factor per rater and divide the scores by it.

1. For each training visit: `obs` = OFF if measured, else ON. Keep reliable rows (`target ≥ 10`, `obs ≥ 3`) and compute the log-ratio `e = log(obs / target)`.
2. Part of `e` comes from the drug, not the rater. The visits are therefore split into **measurement channels** (OFF without treatment, OFF with treatment by delay bucket, ON by delay bucket), and the 80th percentile of `e` in each channel is subtracted.
3. Each rater's factor is `exp(q80 of the adjusted e − mean over raters)`. Only raters with **≥ 30 visits** get a factor; the others keep 1.
4. `transform` divides `on` and `off` by the factor and adds the column `rater_factor`.

**Second pass (final step, inside `fit` only).** After all features are built, `by12_T` (block E's estimate of the true OFF) is compared with `target`: `e = log(target / by12_T)`, centred by its median. Each rater's factor is multiplied by `exp(−median of its e)`, and all features are recomputed with the refined factors. `predict` only reuses the stored factors and never touches a target.

### 4.4 Block B: treatment-response model (`response_states`)

**A small pharmacodynamic model.** Let *Z* be the patient's true OFF at a visit, *E* ∈ [0.28, 0.80] the maximum relative improvement the drug brings, and *τ* ∈ [0.6, 3.0] h the time for the drug to reach full effect:

```
k_dec(t)    = 1                      if t ≤ 5 h
            = ((13 − t) / 8)²        if 5 h < t < 13 h      (effect wears off)
            = 0                      if t ≥ 13 h
k_on(t, τ)  = min(1, t / τ) · k_dec(t)                      (absorption, then decay)

ON_measured  ≈ Z · (1 − E · k_on(t_on, τ))
OFF_measured ≈ Z · (1 − E · k_dec(t_off))                   (residual effect if t_off < 13 h)
```

**Per-patient inference.** For each patient, a grid of 53 × 25 values of (*E*, *τ*) gets a prior: a skewed bump for *E* and a Gaussian around 1.48 h for *τ*. Every visit with both ON and OFF (and OFF ≥ 4) adds a likelihood that compares the measured ON with OFF × the ratio predicted by (*E*, *τ*). It is computed on raw, uncorrected scores, and made robust by a small uniform floor so that one odd visit cannot dominate. When a delay is missing, it is **marginalised over its empirical distribution** instead of being imputed.

**Output per visit (13 columns):**
- `x`, the posterior mean of the true OFF: the measured `off` when the visit has no ON exam, `off / (1 − E·k_dec)` averaged over the posterior when it has both, `on / (1 − E·k_on)` when only ON was measured;
- its uncertainty: `x_sd`, `x_q10`, `x_q90`, plus `x_lo`, a lower bound equal to the measured score (the true OFF cannot be below it);
- for ON-only visits: `x_plat = on / (1 − E_m)` (the estimate if the drug were at full effect), `k_m` (posterior mean of the ON kernel) and the flag `x_from_on`;
- the patient's `E_m`, `E_sd`, `tau_m` and `tau_sd`, and `n_inf`, the information used (1 per visit with both exams, 0.5 when its ON delay is unknown).

A visit with neither score would be interpolated along age. This safety net never triggers on the competition data: every train and test visit has at least one exam.

### 4.5 Block C: trajectory features (`compute_features`)

All computed **per patient, from that patient's own visits**, sorted by age (76 features):

- **History:** number of visits, rank, relative position, age gaps to the previous and next visits.
- **ON and OFF summaries:** mean, min, max, std, first, last, count, values at ±1 and ±2 visits, forward/backward fill, linear trend over age (slope and fitted value).
- **Disease-time curves.** With `u = age − age_at_diagnosis + 10`, a polynomial of degree ≤ 3 *without intercept* in `u/10` is fitted to:
  - the **cumulative maximum** of `x` (the disease does not regress);
  - `x` itself, with **expectiles** 0.7, 0.8 and 0.9;
  - leave-one-out versions;
  - a **ratchet** (a curve that would decrease is pushed up by 2 % instead).

  The same fits are repeated on the pessimistic estimate `x_q10` and on OFF exams only.

### 4.6 Block E: Bayesian line model (`bayes_features`)

**Idea.** Over a few years, a patient's true OFF grows roughly along a line `L(age) = a + b · (age − first age)`.

- **Grid:** intercept `a` on integers, slope `b` from 0.8 to 3.2 points/year (prior centred at 2.2), and a coarser (*E*, *τ*) grid with the same prior as block B.
- **One interval per visit.** Each measured score gives an *interval* for the latent score. It accounts for rounding (±0.5), the rater factor, a small slack and the drug kernels. Unknown delays become a mixture over typical delays.
- **Likelihood:** `Φ((hi − R)/σ) − Φ((lo − R)/σ)` with `R = round(L)` and `σ = √(4 + 2·clip(R, 0, 30))`, plus a robust floor.
- **Posterior summaries:** slope, efficacy, onset time, log-evidence per visit.
- **256 deterministic quantile draws** of (line, *E*, *τ*). For each draw, the latent scores are projected into their intervals (Z, plus a stochastic version Z2 with a fixed seed). We take `C = max(line, running max of Z)`, smooth it with the same no-intercept cubic, and apply the ratchet. Averaging over the draws gives `by_T`, `by_T2`, `by12_T` and their spreads (27 features).
- If `age_at_diagnosis` is missing, the curves average over 4 plausible diagnosis delays.

**7 derived features** combine blocks C and E: `zb`, the curves refitted on `zb`, `by_T − curve` and `line − Z`.

### 4.7 Model and final smoothing

- The final table has **133 features** (confirmed by `len(est.feature_names_in_)` in the 16 October analysis run). `Index`, `patient_id`, `rater_id` and `ledd` are dropped (the rater is now represented by `rater_factor`), and `cohort` and `gene` are integer-coded.
- **5 × `HistGradientBoostingRegressor`**: learning rate 0.02, 1,600 iterations, 63 leaves, `min_samples_leaf` 30, L2 = 1.0, `max_features` 0.5, seeds 0 to 4, no early stopping. They are averaged.
- **1 × `ExtraTreesRegressor`**: 300 trees, `min_samples_leaf` 3, `max_features` 0.33, seed 0, NaN → −999.
- **Blend:** `0.6 × boosting + 0.4 × ExtraTrees`.
- **Block D (`smooth_predictions`).** For each patient with ≥ 2 visits, the predictions are replaced by `0.2·p + 0.8·(cubic fit of p over u)`, floored at 0 and made non-decreasing with the ratchet. Finally everything is clipped to [0, 132].

### 4.8 Why there is no leakage

- The **target** is used only inside `fit` (rater factors, refinement, tree ensembles), on the training fold.
- Blocks B, C and E are **per-patient transformations of X**: they use all the visits of the *same* patient, including later ones. This is legitimate here because `X_test` gives each test patient's full visit history at once, and no information ever flows between patients.
- Validation is always **patient-grouped** (`GroupKFold(5)` on `patient_id`), and the script asserts train/test patients are disjoint.

### 4.9 Code map

Line numbers refer to `bob_pipeline.py` as delivered (1,689 lines).

| Line | Object | Role |
|---|---|---|
| 27 | constants | `RUN_NAME`, paths (`ROOT`, `data/`, `submissions/`), column lists, typical drug delays, (*E*, *τ*) grid and prior |
| 70 | `load_data` | reads and merges the CSVs, runs the checks of §4.2 |
| 114 | `_visit_channel` | measurement channel of a visit (OFF only, OFF + ON by OFF delay, ON only by ON delay), used by block A |
| 142 | `RaterCorrector` | **block A**: `fit` (line 151) learns one factor per rater, `transform` (line 185) divides the scores by it |
| 199 | `_k_dec`, `_k_on` | drug kernels: wear-off, and absorption then wear-off |
| 213 | `_posterior_and_states_one_patient` | **block B** for one patient: (*E*, *τ*) posterior, then the 13 columns of §4.4 |
| 435 | `response_states` | runs block B on every patient in parallel |
| 458 | `_ols_fit` … `_adjusted_off_curve` | curve tools: least squares, weighted quantile, expectile, ratchet, no-intercept polynomial basis |
| 548 | `compute_features_one_patient` | **block C** for one patient (the 76 trajectory features) |
| 758 | `compute_features` | runs block C on every patient in parallel |
| 781 | `BY_*` constants | block E grids and priors, delay mixtures, `BY_N_DRAWS = 256` |
| 816 | `_by_sd_vec`, `_by_visit_intervals`, `_by_G_table` | block E: noise model, one latent interval per visit, likelihood table |
| 922 | `bayes_features_one_patient` | **block E** for one patient: posterior over the line, 256 draws, the 27 features |
| 1273 | `bayes_features` | runs block E in process batches |
| 1306 | `smooth_predictions` | **block D**: patient-level smoothing of the predictions |
| 1347 | `TrajectoryRegressor` | the estimator: 6 constructor hyper-parameters (boosting settings of §4.7), `_build_features` (line 1372), `fit` (line 1465, including the second rater pass), `predict` (line 1532) |
| 1551 | `run_cv` | step 3: GroupKFold(5) on `patient_id`; prints the RMSE of each fold, their mean ± std, the out-of-fold RMSE and R², and the constant baseline |
| 1587 | `run_skore_report` | step 4: `skore.EstimatorReport` on fold 1, pushed to Skore Hub as `RUN_NAME` |
| 1629 | `run_submission` | step 5: fit on all training visits, predict `X_test`, check and write the CSV |
| 1661 | `main` | command-line options `--no-cv` and `--no-skore` |

---

## 5. What makes the model original

1. **Hybrid "physics + ML".** Instead of asking trees to discover drug pharmacology, we wrote a small pharmacodynamic model (absorption, plateau, wear-off) and *inferred* each patient's drug response. The trees then correct what the model misses.
2. **Uncertainty, not just point estimates.** Unknown delays are integrated out, never imputed. Each latent score comes with a posterior spread and quantiles, which the boosting can exploit.
3. **Disease-progression priors.** Monotone, ratcheted, no-intercept polynomial curves in disease time encode that Parkinson's does not regress and starts near zero.
4. **Explicit rater de-biasing in two passes.** The second pass uses the model's own best estimate of the true score.
5. **Engineering.** All of this is one standard scikit-learn estimator. It works unchanged with `skore.EstimatorReport`, `GroupKFold`, `clone` and the Kaggle prediction, and is fully reproducible (fixed seeds, max difference 3.6 × 10⁻¹⁴ on re-run).

---

## 6. Results

### 6.1 From baseline to final model

| Model | Skore Hub report | Evaluation | Local RMSE | Kaggle public | Kaggle private |
|---|---|---|---|---|---|
| Dummy (mean) | `01_dummy` | random 80/20 split | 16.48 | 16.421 | 16.570 |
| Ridge (8 numeric cols, median-imputed) | `02_ridge` | random 80/20 split | 10.39 | 10.098 | 10.259 |
| Ridge | `03_grouped_cv_ridge` | GroupKFold(5) | 10.44 ± 0.20 | – | – |
| HistGradientBoosting (numeric, NaN kept) | `04_hgbr` | GroupKFold(5) | 7.43 ± 0.14 | 7.204 | 7.325 |
| skrub `tabular_pipeline` (+ cohort, gene, rater_id) | `05_tabular_pipeline` | GroupKFold(5) | 7.43 | – | – |
| Bob step 2: treatment-response states | `bob_02_states` | fold 1 of GroupKFold(5) | 6.97 | – | – |
| Bob step 3: + trajectories + smoothing | `bob_03_traj` | fold 1 of GroupKFold(5) | 2.24 | 2.258 | 2.132 |
| **Bob step 6: final** | **`bob_06_final`** | fold 1 of GroupKFold(5) | **2.09** | **2.264** | **2.003** |

*Kaggle columns: the 02_ridge row is the Ridge file submitted as `02_ridge.csv`, and the HGB row is `04_hgbr.csv`.*

**Final private leaderboard (top 3):** 1. Edualc Pro 1.876 · 2. Jewbuzz 1.980 · **3. mobutu 2.003**.

**Public vs private.** `bob_06_final` is slightly *worse* than `bob_03_traj` on the public slice (2.264 vs 2.258) but clearly better on the private one (2.003 vs 2.132). We chose the final file on our patient-grouped estimate (2.09 vs 2.24), not on the public leaderboard, and the private results confirmed that choice.

### 6.2 Final model diagnostics (`bob_06_final`, fold 1)

| | RMSE | MAE | R² |
|---|---|---|---|
| Train (35,672 visits) | 0.66 | 0.45 | 1.00 |
| Test (8,918 unseen patients) | **2.09** | **1.35** | **0.98** |

- **Predicted vs actual:** a tight band along the diagonal over the whole 0 to 90 range, with no visible compression at the extremes.
- **Residuals:** mostly within ±5 points, a handful up to about ±12.
- **"Potential overfitting" flag.** skore raises it because train error (0.66) is much lower than test error (2.09). This is expected for 1,600-iteration boosting trees, which nearly memorise the training rows. What matters is that the **test** error on unseen patients (2.09) matches the hidden Kaggle test (2.00 to 2.26). The model generalises. Stronger regularisation could narrow the gap, but we did not have time to test whether it would improve the test error.

---

## 7. Engineering notes

- **Parallelism.** Blocks B and C run per patient with `joblib` threads, and block E with processes in batches (8 batches per CPU core) to amortise overhead.
- **Cost.** Block E dominates the runtime. Bob's vectorised rewrite (numpy broadcasting over the (*a*, *b*, *E*, *τ*) grid) is what made a full training run possible within the session.
- **Determinism.** Every random source is seeded: boosting seeds 0 to 4, ExtraTrees seed 0, the Z2 draws `default_rng(12345)` per patient, and `GroupKFold` without shuffling.
- **Remaining non-determinism** comes only from floating-point summation order: ≤ 4 × 10⁻¹⁴ on the same machine, about 0.07 on average across OS/CPU.
- **Warnings you will see.** pandas `PerformanceWarning: DataFrame is highly fragmented`, because columns are added one by one (harmless, it only affects speed). A numpy `divide by zero in log` comes from `np.where` evaluating both branches; the masked values are discarded.

---

## 8. Workbook questions: Day 1

*Numbers below are computed on `X_train` / `y_train` / `X_test`, or read from our Skore Hub reports.*

### Exploring the data (EDA)

**Q1. How many visits and patients? Visits per patient?**
Train: **44,590 visits, 5,576 patients**. Test: **11,013 visits, 1,395 patients**, none of them in train. A patient has **4 to 12 visits**, median 7, mean 8.0 (same median and maximum in test).

**Q2. Most missing columns? Visits without OFF / ON?**
The three most missing columns are `time_since_intake_off` (**78.8 %**), `time_since_intake_on` (**46.4 %**) and `off` (**42.4 %**), followed by `ledd` 36.6 %, `gene` 32.4 %, `on` 29.6 % and `age_at_diagnosis` 5.2 %.
- **42.4 %** of visits have no OFF score and **29.6 %** have no ON score.
- **No visit misses both**: every visit has at least one exam.
- Visit types: ON + OFF 27.9 %, OFF only 29.6 %, ON only 42.4 %.

**Q3. Distribution of `target`?**
It ranges from **0 to 109.5**, inside the theoretical 0 to 132, and 98 % of visits lie between 1.8 and 73.4. Mean 37.5, median 37.3, standard deviation 16.5. Skewness is **0.05**, so the distribution is essentially symmetric and needs no log transform.

**Q4. Columns most associated with `target`? Is `off` a copy of it?**
Pearson correlation with `target`:
- **`off` 0.87**, **`on` 0.67**;
- disease duration (`age − age_at_diagnosis`) **0.54**;
- `age` 0.31, `ledd` 0.30;
- `age_at_diagnosis` 0.13, the delays ≈ 0.

`off` is a **strong but biased** proxy, not a copy: true OFF is on average **5.4 points higher**, and using `off` as the prediction gives RMSE **10.2**. `on` sits **21.8 points below** the target on average, which is the drug effect, and gives RMSE 23.9.

**Q5. Is `ledd` missing at random?**
No. Missing `ledd` is somewhat more frequent in cohort B (42.6 %) than in cohort A (35.9 %), but the real driver is treatment:
- **whenever `on` is missing, `ledd` is missing too (100 %)**, against 9.9 % when an ON exam exists;
- visits without `ledd` have a much lower true OFF (**25.6 vs 44.3**).

Clinically, a missing dose means the patient is **not (yet) on levodopa**: earlier disease, hence no ON exam. The missingness is informative, which is why tree models that keep NaNs beat imputation.

**Q6. Columns *not* to feed a model?**
- **`Index`**: a row id. The model could only learn the order of rows.
- **`patient_id`**: lets the model memorise patients. It is useless on new patients and leaks within a random split. We use it only to group visits and for `GroupKFold`.
- **`target`** obviously, and anything computed from it outside `fit`.
- In our final model, the raw `rater_id` is also replaced by a learned `rater_factor`, and raw `ledd` is not used (its missingness duplicates "no ON exam").

### Dummy baseline (`01_dummy`)

**Q7. Dummy RMSE vs. std of `target`?**
Dummy RMSE = **16.48** (test split of 8,918 visits), against a `target` standard deviation of **16.50**. They are almost equal because a model that always predicts the mean has, by definition, an RMSE equal to the spread of `target` around that mean (R² ≈ 0, here −2.3 × 10⁻⁶).

**Q8. Shape of the prediction-error plot?**
In *actual vs predicted*, all 8,918 points form **one vertical line** at the training mean (≈ 37.5), while actual values range from 0 to about 78. In *residual vs predicted*, the residuals form a vertical stripe from about −38 to +40. A perfect model would put every point **on the diagonal** (predicted = actual), with all residuals at 0.

**Q9. How much must a model beat the dummy for the gain to be real?**
Our grouped-CV fold-to-fold standard deviations are **0.14 to 0.20 RMSE**. A difference smaller than about **2 standard deviations (≈ 0.3 to 0.4)** cannot be distinguished from split noise. Against the dummy, Ridge's −6.1 is far beyond that threshold. Between strong models, 0.1 differences need a repeated or grouped CV to be trusted.

---

## 9. Workbook questions: Day 2

### 1. Ridge

**Q10. By what percentage does Ridge lower the RMSE vs the dummy?**
16.48 → **10.39**, that is **−37 %** (R² from 0 to 0.60). This is a big first win from just 8 numeric columns, driven mostly by `off` and `on`.

**Q11. Largest coefficient? Signs of `off` and `on`?**
Coefficients (read from the Skore Hub chart; intercept ≈ −2.65):

| Feature | Coefficient |
|---|---|
| `time_since_intake_on` | **+1.73** (largest in absolute value) |
| `age` | +1.07 |
| `age_at_diagnosis` | −0.95 |
| `off` | +0.62 |
| `on` | +0.52 |
| `sexM` | −0.19 |
| `time_since_intake_off` | −0.16 |
| `ledd` | ≈ 0 |

- `off` and `on` are both **positive**, as expected: a higher measured score means a higher true OFF.
- `age` and `age_at_diagnosis` have **opposite signs and almost the same size**. Ridge rediscovered **disease duration** (`age − age_at_diagnosis`) on its own.

**Q12. Why can't raw coefficient sizes be compared?**
A coefficient is "points of target per unit of the feature", and units differ wildly: hours for delays, years for ages, MDS-UPDRS points for scores, **milligrams** for `ledd`. Multiplying each coefficient by the feature's standard deviation reverses the ranking:
- `time_since_intake_on`: +1.73 × 0.87 h ≈ **1.5 points**;
- `off`: 0.62 × 13.1 ≈ **8.1 points**;
- `age`: 1.07 × 11.5 ≈ **12.3 points** (largely cancelled by `age_at_diagnosis`, −10.0).

`ledd`'s coefficient looks like zero because one milligram is a tiny unit. To compare coefficients directly, standardise the features first.

### 2. Tuning `alpha`

*Q13, Q14, Q19, Q22, Q23 and Q25 were computed on 16 October by `scripts/lab_answers.py`, a script written by Bob and run in Bob's terminal. It evaluates locally with skore and pushes nothing to the Hub. Raw output: `lab_answers_output.txt`.*

**Q13. How much does RMSE move with `alpha`?**
Barely. We evaluated Ridge on the 8 numeric columns with GroupKFold(5):

| `alpha` | 0.01 | 0.1 | 1 | 10 | 100 | 1,000 | 10,000 |
|---|---|---|---|---|---|---|---|
| RMSE (mean ± std over 5 folds) | 10.5965 ± 0.24 | 10.5965 | 10.5965 | 10.5965 | 10.5965 | 10.5966 | 10.6046 |

Across six orders of magnitude, the RMSE moves by **0.008**, thirty times less than the fold-to-fold spread (0.24). The day-1 report `03_grouped_cv_ridge` (10.44 ± 0.20) came from a separate run with a slightly different setup.

`alpha` matters so little because the penalty `alpha × Σ coef²` competes with a squared-error term summed over about 35,700 training rows. With only 8 features and that many rows, the data dominates, and even `alpha = 10,000` hardly constrains the fit.

**Q14. Do the coefficients change between the smallest and largest `alpha`?**

| Feature | α = 0.01 | α = 10,000 | Change in size |
|---|---|---|---|
| `off` | 0.590 | 0.594 | +0.7 % |
| `on` | 0.478 | 0.468 | −2.0 % |
| `age` | 1.073 | 1.052 | −1.9 % |
| `age_at_diagnosis` | −0.958 | −0.934 | −2.5 % |
| `time_since_intake_on` | 1.704 | 1.306 | **−23 %** |
| `time_since_intake_off` | −0.155 | −0.135 | −13 % |
| `sexM` | −0.200 | −0.099 | **−50 %** |
| `ledd` | −0.0005 | −0.0001 | −78 % (negligible either way) |

The coefficients that carry the prediction (scores and ages) barely move. Only those of **low-variance features** (a 0/1 sex flag, delays of a few hours) shrink noticeably. Because the features are not scaled, the same `alpha` penalises some features much more than others (see Q12). Even so, the predictions hardly change, since those features contribute little.

### 3. Patient-grouped CV

**Q15. Grouped CV vs random split: which model's score changed more?**
- Ridge: 10.39 (random, `02_ridge`) → 10.44 ± 0.20 (grouped, `03_grouped_cv_ridge`), +0.05.
- HGB: 7.34 (random, `04_hgbr_final`) → 7.43 ± 0.14 (grouped, `04_hgbr`), +0.09.

The more flexible model moved more, as expected: a tree ensemble can partly recognise a patient it has already seen, a straight line cannot. Both gaps stay small at this stage, because these models only see per-visit columns. The gap becomes dangerous as soon as patient-level features enter the model (see Q16).

**Q16. Which estimate is closer to Kaggle? Which one to trust?**

| | Random split | Grouped CV | Kaggle public / private |
|---|---|---|---|
| Ridge | 10.39 | 10.44 | 10.10 / 10.26 |
| HGB | 7.34 | 7.43 | 7.20 / 7.33 |

With per-visit features only, both estimates are close to Kaggle. The lesson came later on Day 1 (7 October), when we tried **patient-aggregate features**:
- `07_patient_aggregates` showed **5.29** locally;
- the same model scored **11.43** on Kaggle.

The local estimate did not carry over to new patients. We treated this as leakage, and our next submission was an explicit **anti-leakage** fix (`02_anti_leakage`, 7.25). From then on, we only trusted **patient-grouped** validation, which is what the final pipeline uses everywhere.

### 4. HistGradientBoosting

**Q17. Does HGBR beat Ridge on every fold?**
**Yes, on every fold, not just on average:** 7.43 ± 0.14 against 10.44 ± 0.20, on the same deterministic GroupKFold splits. With 5 folds, no fold can deviate from its mean by more than about 2 standard deviations. HGB's worst fold is therefore ≤ 7.7 and Ridge's best fold ≥ 10.0: a 3-point gap that noise cannot close.

**Q18. Fit/predict times, worth it?**
- Fit: 0.51 s against 0.02 s, about **25× slower**.
- Predict: 0.010 s against 0.0009 s, about 11× slower.

Both stay under a second on 35,000 rows, for **−29 % RMSE** (10.44 → 7.43). Clearly worth it.

**Q19. Most important features (permutation importance) vs Ridge?**
We computed HGB permutation importance on fold 1: the RMSE increase when one column is shuffled, 10 repeats. For Ridge, we used `|coef × std|` as its importance.

| Rank | HGB: Δ RMSE when shuffled | Ridge: \|coef × std\| |
|---|---|---|
| 1 | **`off` +7.58** ± 0.11 | `age` 12.7 |
| 2 | **`on` +5.34** ± 0.05 | `age_at_diagnosis` 10.3 |
| 3 | `age` +2.19 | `off` 7.5 |
| 4 | `age_at_diagnosis` +1.71 | `on` 4.4 |
| 5 | `time_since_intake_on` +0.27 | `time_since_intake_on` 1.5 |
| 6 | `ledd` +0.06 | `time_since_intake_off` 0.19 |
| 7 | `time_since_intake_off` +0.004 | `ledd` 0.14 |
| 8 | `sexM` +0.003 | `sexM` 0.10 |

**HGB relies first on the measured scores.** Ridge's top two, `age` and `age_at_diagnosis`, are two large effects of opposite sign that mostly cancel out, because what matters is their difference, the disease duration. Permutation importance measures each column on its own: shuffling `age` breaks that difference and costs 2.2 points, a real but secondary effect. Both models agree on the bottom of the ranking: delay to the OFF exam, dose and sex add almost nothing to these simple models.

### 5. skrub `tabular_pipeline`

**Q20. Did adding `gene` and `cohort` lower the RMSE beyond fold spread?**
**No:** 7.43 with the categorical columns against 7.43 ± 0.14 without them. Zero gain, well inside the noise.

**Q21. Which encoder did `TableVectorizer` pick for each string column?**

| Column | Distinct values | TableVectorizer slot | Encoder |
|---|---|---|---|
| numeric columns | – | `numeric` | `PassThrough` (HGB keeps NaNs) |
| `cohort` | 2 | `low_cardinality` | `ToCategorical`, native categories for HGB (not one-hot, because the downstream model is a gradient-boosting tree) |
| `gene` | 4 | `low_cardinality` | `ToCategorical` |
| `rater_id` | **50** | `high_cardinality` (above skrub's default threshold of 40) | `StringEncoder` (30 tf-idf components on character n-grams) |
| (no datetime column) | – | `datetime` | `DatetimeEncoder`, unused |

The choice matches cardinality. For `rater_id`, though, it is an odd representation: character n-grams of identifiers such as "R36" carry no meaning in themselves. The trees still extract a little rater signal through it (shuffling `rater_id` costs +0.35 RMSE, see Q23). Our final model handles raters explicitly instead, with one multiplicative factor each (block A).

### 6. skrub DataOps

**Q22. Same model as step 5: same scores?**
**No.** The DataOp is slightly worse **on every fold**, by 0.09 to 0.17:

| Fold | 1 | 2 | 3 | 4 | 5 | Mean ± std |
|---|---|---|---|---|---|---|
| `tabular_pipeline` (step 5) | 7.57 | 7.67 | 7.33 | 7.39 | 7.64 | **7.52 ± 0.14** |
| DataOp (step 6) | 7.73 | 7.81 | 7.42 | 7.56 | 7.75 | **7.65 ± 0.14** |

The vectoriser and HGB are identical; the difference is the **input columns**. Step 5 dropped `Index` and `patient_id` by hand, while the DataOp of the lab only drops `target` (Q23). The model therefore receives two identifier columns that cannot generalise to new patients, and it wastes splits on them.

**Q23. Which columns does `X_op` contain? Do `Index` / `patient_id` appear in feature importance?**
`X_op` has **13 columns**: `Index`, `patient_id`, `cohort`, `sexM`, `gene`, `age_at_diagnosis`, `age`, `ledd`, `time_since_intake_on`, `time_since_intake_off`, `rater_id`, `on`, `off`. That is everything except `target`, **identifiers included**.

Permutation importance on fold 1 (RMSE increase when shuffled, 5 repeats, baseline 7.75):

| Columns | Δ RMSE |
|---|---|
| `off` | +7.49 |
| `on` | +5.35 |
| `age` | +1.10 |
| `age_at_diagnosis` | +0.61 |
| `rater_id` | +0.35 |
| `time_since_intake_on` | +0.25 |
| `ledd` | +0.11 |
| `gene`, `cohort` | +0.02, +0.01 |
| `sexM`, `time_since_intake_off` | ≈ 0 |
| **`Index`** | **−0.004** |
| **`patient_id`** | **−0.026** |

`Index` and `patient_id` have **zero or even negative importance**: shuffling them very slightly *improves* the score. With patient-grouped CV, a memorised patient never reappears in the held-out fold, so an identifier is pure noise. That noise is what costs the 0.13 RMSE seen in Q22. Under a random row split, the same identifiers could look useful, because the model would recognise patients it had already seen. That would be **leakage**.

*Note: shuffling the text columns (`patient_id`, `rater_id`, `gene`, `cohort`) triggered a numpy warning about pandas string arrays, so their values are approximate.*

### Wrap-up

**Q24. Which single change gave the biggest improvement? Which gave none?**

| Change | RMSE before → after |
|---|---|
| Dummy → Ridge | 16.48 → 10.39 (−37 %) |
| Ridge → HGB with NaNs kept | 10.44 → 7.43 (−29 %) |
| **+ patient trajectories and smoothing** (Bob step 3) | **6.97 → 2.24 (−68 %, the biggest single gain)** |
| + Bayesian line, ExtraTrees blend, rater refinement (steps 4 to 6) | 2.24 → 2.09 (−7 %) |
| **Adding `gene` / `cohort`** | **7.43 → 7.43 (no gain)** |
| Grouped CV instead of random split | not an improvement, a correction of an over-optimistic estimate (small here, see Q15–Q16) |

*Dummy → Ridge uses the random 80/20 split; the other lab rows are 5-fold grouped CV means; Bob rows are fold 1 of the same GroupKFold(5).*

The data is longitudinal: a patient's other visits are the most informative input.

**Q25. What do the visits our best model gets most wrong have in common?**
We refit the final `TrajectoryRegressor` on fold 1. It gave RMSE **2.0928**, identical to the `bob_06_final` report, with 133 features. We then compared its worst visits with the whole fold (8,918 visits): the worst 1 % (90 visits, |error| ≥ 8.1) and the worst 5 % (446 visits, |error| ≥ 4.3).

| | Worst 1 % | Worst 5 % | All |
|---|---|---|---|
| OFF exam missing | **62 %** | 60 % | 42 % |
| ON exam missing | **10 %** | 13 % | 29 % |
| Dose (`ledd`) missing | 18 % | 21 % | 37 % |
| Years since diagnosis (median) | **8.6** | 6.6 | 5.2 |
| True OFF (median) | **58.5** | 45.3 | 37.6 |
| True OFF (90th percentile) | 85.4 | 67.3 | 60.1 |
| Patient's **last** visit | **32 %** | 23 % | 12.5 % |
| Cohort B | **21 %** | 22 % | 11 % |
| Gene GBA+ | **26 %** | 17 % | 14 % |
| Mean signed error (prediction − truth) | **−2.29** | −1.25 | +0.07 |

The hardest visits are **advanced, severe, treated patients whose OFF exam was skipped**. Their true OFF has to be reconstructed from an ON score through the drug-response model, which is the most uncertain path. They are often the **patient's last visit**, where the trajectory curve has no later visit to lean on. Cohort B and the **GBA+** mutation are over-represented, about twice their share. Finally, the model **under-estimates** them on average (−2.3 points): it is slightly too conservative on the most severe end, a classic regression-to-the-mean effect of smooth curves and tree ensembles.

**Q26. Which modelling problem from CONTEXT.md have we not addressed? Next feature?**
All three named problems are tackled:
- **temporal progression**, with monotone trajectory curves and the Bayesian line;
- **drug timing**, with the pharmacodynamic kernels and the (*E*, *τ*) inference;
- **missingness**, by marginalising unknown delays, keeping NaNs in trees and interpolating along age.

What we have **not** used is the **dose**: `ledd` is dropped, and the drug efficacy *E* is estimated per patient regardless of dose. The next feature would be a **dose–response link**, making *E* (or the ON/OFF ratio) depend on `ledd`.

Q25 points to a second candidate: **gene- or cohort-specific progression slopes** in the Bayesian line, whose slope prior is currently shared by all patients. GBA+ patients and cohort B are twice as frequent among our worst errors, and the model under-estimates late, severe visits.

---

## 10. Limitations and next steps

- **Runtime.** About 14 minutes per fit makes hyper-parameter search expensive; block E is the bottleneck.
- **Fixed priors.** The (*E*, *τ*), slope and kernel shapes are fixed by hand. Learning them (empirical Bayes) or validating them per cohort would make the model more robust.
- **Train/test gap.** Train RMSE 0.66 against test 2.09: stronger regularisation or fewer boosting iterations could be explored.
- **Severe, late visits.** The model under-estimates them by about 2 points on average (Q25), especially at a patient's last visit and when the OFF exam is missing.
- **Unused dose and genetics.** Dose–response and gene-specific progression (Q26).
- **Engineering.** Building the feature table with a single `pd.concat` would remove the fragmentation warnings and speed up the pipeline.

---

## 11. Appendix

### Files in this folder

| File | Content |
|---|---|
| `bob_pipeline.py` | the code that produced the submission (written by Bob, unchanged since 14/10 09:54) |
| `bob_06_final.csv` | the file submitted and selected on Kaggle |
| `DOCUMENTATION.md` | this document |
| `SUBMISSION.md` | evidence record: Kaggle submission, Skore Hub report, fingerprints, reproduction tests |
| `bob_history/discussion_1_BOB.json`, `discussion_2_BOB.json` | exports of the two Bob conversations of 14 October that wrote `bob_pipeline.py` (API key masked) |
| `bob_history/discussion_3_BOB.json` | full export of the 16 October Bob conversation (11:55–12:28): Bob writes `lab_answers.py`, drafts a documentation (`DOCUMENTATION_BOB.md`, not included here), then fixes the script after its first run crashed (no API key in this conversation) |
| `lab_answers.py`, `lab_answers_output.txt` | analysis script written by Bob on 16 October and its output (answers Q13, Q14, Q19, Q22, Q23, Q25). To re-run it, put it next to `bob_pipeline.py` in the repo's `scripts/` folder and run `python scripts/lab_answers.py` (about 10 minutes, nothing is pushed to Skore Hub). |

### Links and fingerprints

- Skore Hub report: https://skore.probabl.ai/mobutu/bobathon-esilv/estimators/82325 (`bob_06_final`, 14/10/2026 10:30, learner `TrajectoryRegressor`)
- Kaggle competition: https://www.kaggle.com/competitions/bobathon-esilv
- SHA-256 of `bob_06_final.csv`: `5aab8833bfb2e880e2343da5c2efa23929195c4e9eb479c33d29e3ca1c0e114e`
- SHA-256 of `bob_pipeline.py`: `92c677bcaafb9e25e8d0a7efe54fe5499d0f41c1078126f3e67ac6623de9bb22`
