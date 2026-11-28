# Parkinson's disease – predicting the true OFF motor score

Kaggle competition: **Bobathon ESILV – Probabl x IBM** (October 2026).
Team **mobutu**: Grégory Anamoutou, Solal Pieri and **Cyprien Siauve**.

My role: I gave most of the instructions to IBM Bob and checked its results.

**Result: 3rd out of 294 teams** (private leaderboard, RMSE **2.003**; public 2.264).
A model that always predicts the mean gets 16.57, so our model removes 88% of the error.

Skore Hub report: <https://skore.probabl.ai/mobutu/bobathon-esilv/estimators/82325>
Kaggle competition: <https://www.kaggle.com/competitions/bobathon-esilv>

## Goal

For each patient visit, predict the true OFF MDS-UPDRS motor score (0 to 132). The measured score is biased by:

- the **rater**: each clinician scores a bit higher or lower;
- **drug timing**: an OFF exam done too soon after a dose still carries some drug effect;
- **missing exams**: many visits only have an ON score.

Regression problem, scored with the RMSE (lower is better).

## Data

- Training: 44,590 visits from 5,576 patients. Test: 11,013 visits from 1,395 other patients.
- Columns: cohort, sex, gene, age, age at diagnosis, drug dose (LEDD), ON and OFF scores, delays since the last dose, rater.
- The competition data is not included in this repository.

## Method

Everything is in one scikit-learn estimator, `TrajectoryRegressor` (`scripts/bob_pipeline.py`):

1. **Rater correction.** One multiplicative factor per rater (raters with at least 30 visits), learned on the training data. It is refined a second time inside `fit`.
2. **Treatment-response model.** A small drug model (absorption, then wear-off). For each patient, we estimate the drug efficacy *E* and the onset time *τ*, then an estimate of the true OFF at each visit, with its uncertainty. Missing delays are averaged over their usual values, not imputed.
3. **Patient trajectory features** (76). History, trends, and curves over disease time that never go down, because Parkinson's does not regress.
4. **Bayesian line model** (27 features). Each patient's true OFF is modelled as a line over time, with 256 draws from the posterior.
5. **Models.** 5 HistGradientBoosting (seeds 0 to 4) × 0.6 + 1 ExtraTrees × 0.4, on 133 features.
6. **Smoothing per patient.** Predictions are smoothed along disease time, made non-decreasing, and clipped to [0, 132].

**Validation:** `GroupKFold(5)` on `patient_id`, so that a patient is never in both train and validation. The target is only used inside `fit`.

## Results

| Model | Local RMSE | Kaggle private |
|---|---|---|
| Dummy (mean) | 16.48 | 16.570 |
| Ridge | 10.39 | 10.259 |
| HistGradientBoosting | 7.43 | 7.325 |
| + treatment-response model | 6.97 | – |
| + trajectories and smoothing | 2.24 | 2.132 |
| **Final model** | **2.09** | **2.003** |

Local RMSE: the first two rows use a random 80/20 split, the others fold 1 of the grouped CV.

## How the code was made

The competition required **IBM Bob** (AI coding assistant) and **skore** (model evaluation).
Bob wrote `bob_pipeline.py` step by step on 14 October 2026, following our instructions. Each version was evaluated with a skore `EstimatorReport` on Skore Hub. The Bob conversations are in `bob_history/` (API key masked).

## Repository

| File | Content |
|---|---|
| `scripts/bob_pipeline.py` | Final code |
| `submissions/bob_06_final.csv` | Submitted predictions (3rd place) |
| `DOCUMENTATION.md` | Full documentation: method, results, workbook answers |
| `SUBMISSION.md` | Details of the final submission (in French) |
| `scripts/lab_answers.py`, `lab_answers_output.txt` | Code and output for the workbook questions |
| `bob_history/` | Bob conversations |

## How to run

Put the competition files in `data/` (`X_train.csv`, `y_train.csv`, `X_test.csv`, `sample_submission.csv`), then:

```bash
python scripts/bob_pipeline.py --no-cv --no-skore
```

The script writes `submissions/bob_06_final.csv`. A full fit takes about 15 to 20 minutes.

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, joblib, skore, IBM Bob.
