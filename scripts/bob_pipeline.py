"""
bob_pipeline.py — Bobathon regression pipeline (single evolving file).

Usage:
    python scripts/bob_pipeline.py [--no-cv] [--no-skore]
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.special
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RUN_NAME = "bob_06_final"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SUBMISSIONS_DIR = ROOT / "submissions"

NUMERIC_COLS = ["sexM", "age_at_diagnosis", "age", "ledd",
                "time_since_intake_on", "time_since_intake_off", "on", "off"]
CATEGORICAL_COLS = ["cohort", "gene", "rater_id"]

# Possible delay distributions (empirical)
T_ON = np.array([
    0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.1, 1.2, 1.3, 1.4,
    1.4, 1.5, 1.6, 1.7, 1.9, 2.0, 2.1, 2.3, 2.5, 2.7,
    3.0, 3.3, 3.7, 4.2, 5.08,
])
T_OFF_RAW = np.array([9.6, 10.4, 11.0, 11.4, 11.7, 12.0, 12.3, 12.6, 12.8, 13.1]
                     + [14.0] * 15)

# Unique values + weights for T_OFF
_t_off_vals, _t_off_counts = np.unique(T_OFF_RAW, return_counts=True)
T_OFF_VALS = _t_off_vals
T_OFF_W    = _t_off_counts / _t_off_counts.sum()

# Treatment-response grid
_E_GRID   = np.arange(0.28, 0.801, 0.01)
_TAU_GRID = np.arange(0.6,  3.01,  0.1)
E_GRID, TAU_GRID = np.meshgrid(_E_GRID, _TAU_GRID, indexing="ij")  # (nE, nT)
E_FLAT   = E_GRID.ravel()
TAU_FLAT = TAU_GRID.ravel()

# Log prior over (E, tau)
_a  = np.maximum(E_FLAT - 0.295, 1e-6)
_pE = _a**3 * np.exp(-_a / 0.042)
_pE = _pE / _pE.max()
_pT = np.exp(-0.5 * ((TAU_FLAT - 1.48) / 0.36) ** 2)
_LOG_PRIOR = np.log((_pE + 2e-4) * (_pT + 1e-3))
_LOG_PRIOR -= _LOG_PRIOR.max()   # centre for numerical stability

# ---------------------------------------------------------------------------
# 1. Data loading & sanity checks
# ---------------------------------------------------------------------------

def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv")
    X_test  = pd.read_csv(DATA_DIR / "X_test.csv")
    sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # Merge train on Index
    train = X_train.merge(y_train, on="Index", how="inner")

    # Assert no missing targets
    missing_targets = train["target"].isna().sum()
    assert missing_targets == 0, f"{missing_targets} missing targets after merge"

    # Force numeric columns to float
    for col in NUMERIC_COLS:
        train[col] = pd.to_numeric(train[col], errors="coerce").astype(float)
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce").astype(float)

    # Replace negative values in on, off, ledd with NaN
    for col in ["on", "off", "ledd"]:
        train.loc[train[col] < 0, col] = np.nan
        X_test.loc[X_test[col] < 0, col] = np.nan

    # Unique Index check
    assert train["Index"].is_unique, "Duplicate Index values in train"
    assert X_test["Index"].is_unique, "Duplicate Index values in test"

    # No test patient_id leaks into train
    train_patients = set(train["patient_id"].unique())
    test_patients  = set(X_test["patient_id"].unique())
    overlap = train_patients & test_patients
    assert len(overlap) == 0, f"Patient leakage: {overlap}"

    # Report
    print(f"Train  : {len(train):,} visits, {len(train_patients):,} patients")
    print(f"Test   : {len(X_test):,} visits, {len(test_patients):,} patients")

    return train, X_test, sample_submission


# ---------------------------------------------------------------------------
# A. Rater corrector
# ---------------------------------------------------------------------------

def _visit_channel(row):
    """Encode measurement channel for a single visit (scalar version)."""
    has_off  = not np.isnan(row["off"])
    treated  = not np.isnan(row["on"])
    t_on  = row["time_since_intake_on"]
    t_off = row["time_since_intake_off"]

    on_borders  = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    off_borders = np.array([10.0, 12.0, 14.0])

    if np.isnan(t_on):
        d_on = 0
    else:
        d_on = 1 + int(np.digitize(t_on, on_borders))

    if np.isnan(t_off):
        d_off = 0
    else:
        d_off = 1 + int(np.digitize(t_off, off_borders))

    if has_off and not treated:
        return 0
    elif has_off and treated:
        return 1 + d_off
    else:
        return 10 + d_on


class RaterCorrector(BaseEstimator):
    """
    Learns a multiplicative bias factor per rater_id from training data.
    Scores (on, off) are divided by the rater's factor at transform time.
    """

    def __init__(self, min_visits: int = 30):
        self.min_visits = min_visits

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        df = X.copy()
        df["_y"] = y

        # Observed score: off if present, else on (raw, pre-correction)
        obs = df["off"].where(df["off"].notna(), df["on"])
        df["_obs"] = obs

        # Channel per visit
        df["_chan"] = df.apply(_visit_channel, axis=1)

        # Keep only reliable rows
        mask = (df["_y"] >= 10) & (df["_obs"] >= 3) & (df["rater_id"].notna())
        df = df[mask].copy()

        # Residual in log space
        df["_e"] = np.log(df["_obs"] / df["_y"])

        # Remove per-channel q80 (channel-level bias)
        chan_q80 = df.groupby("_chan")["_e"].quantile(0.8)
        df["_e_adj"] = df["_e"] - df["_chan"].map(chan_q80).fillna(0.0)

        # Estimate rater factor: q80 of adjusted residuals
        rater_stats = df.groupby("rater_id")["_e_adj"].agg(["count", lambda s: s.quantile(0.8)])
        rater_stats.columns = ["count", "q80"]
        eligible = rater_stats[rater_stats["count"] >= self.min_visits]

        global_mean = eligible["q80"].mean() if len(eligible) > 0 else 0.0
        self.factors_: dict = {
            rid: float(np.exp(row["q80"] - global_mean))
            for rid, row in eligible.iterrows()
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        factors = X["rater_id"].map(self.factors_).fillna(1.0).values
        X["rater_factor"] = factors
        for col in ["on", "off"]:
            mask = X[col].notna()
            X.loc[mask, col] = X.loc[mask, col] / factors[mask]
        return X


# ---------------------------------------------------------------------------
# B. Treatment-response model (response_states)
# ---------------------------------------------------------------------------

def _k_dec(t: np.ndarray) -> np.ndarray:
    """Decay kernel k_dec(t)."""
    out = np.ones_like(t, dtype=float)
    out = np.where(t >= 13.0, 0.0, out)
    mid = (t > 5.0) & (t < 13.0)
    out = np.where(mid, ((13.0 - t) / 8.0) ** 2, out)
    return out


def _k_on(t: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """On-effect kernel k_on(t, tau). Shapes must broadcast."""
    return np.minimum(1.0, t / tau) * _k_dec(t)


def _posterior_and_states_one_patient(
    pid,
    visits_sorted: pd.DataFrame,
    rater_factors: dict,
    default_off_med: float,
) -> pd.DataFrame:
    """
    Compute posterior (E_m, tau_m, …) and state features (x, x_sd, …)
    for all visits of one patient. Visits are already sorted by age.
    on/off in visits_sorted are already rater-corrected; raw values are
    recovered by multiplying by the rater factor for the likelihood only.
    Returns a DataFrame with original index preserved.
    """
    n_visits = len(visits_sorted)
    orig_index = visits_sorted.index

    # Corrected values (used for state Z estimation)
    on_vals  = visits_sorted["on"].values.astype(float)
    off_vals = visits_sorted["off"].values.astype(float)
    t_on_arr = visits_sorted["time_since_intake_on"].values.astype(float)
    t_off_arr= visits_sorted["time_since_intake_off"].values.astype(float)
    rid_arr  = visits_sorted["rater_id"].values
    rf_arr   = visits_sorted["rater_factor"].values.astype(float)

    n_grid = len(E_FLAT)

    # ---- Check if patient is ever treated ----
    ever_treated = np.any(~np.isnan(on_vals))

    # ---- Log posterior accumulation ----
    log_post = _LOG_PRIOR.copy()
    n_inf = 0.0

    if ever_treated:
        for i in range(n_visits):
            on_corr  = on_vals[i]
            off_corr = off_vals[i]
            t_on_i   = t_on_arr[i]
            t_off_i  = t_off_arr[i]

            if np.isnan(on_corr) or np.isnan(off_corr):
                continue

            f = rf_arr[i]  # rater factor for this visit

            # Raw (observed) scores for the likelihood
            on_raw  = on_corr  * f
            off_raw = off_corr * f

            if off_raw < 4:
                continue

            # Delay sets
            d1_arr = T_ON if np.isnan(t_on_i) else np.array([t_on_i])
            if np.isnan(t_off_i):
                d2_arr = T_OFF_VALS
                w2_arr = T_OFF_W
            else:
                d2_arr = np.array([t_off_i])
                w2_arr = np.array([1.0])

            L_sum = np.zeros(n_grid)
            for d2, w2 in zip(d2_arr, w2_arr):
                k_dec_d2 = _k_dec(np.array([d2]))[0]

                k_on_mat = _k_on(
                    d1_arr[np.newaxis, :],
                    TAU_FLAT[:, np.newaxis],
                )  # (n_grid, n_d1)
                r_mat = (1.0 - E_FLAT[:, np.newaxis] * k_on_mat) / (
                    1.0 - E_FLAT * k_dec_d2
                )[:, np.newaxis]  # (n_grid, n_d1)

                var_mat = 0.3**2 * (1 + f**2) * (1 + r_mat**2) + 0.02
                diff = on_raw - off_raw * r_mat  # raw scores in the residual
                dens = np.exp(-0.5 * diff**2 / var_mat) / np.sqrt(2 * np.pi * var_mat)
                L_sum += w2 * dens.mean(axis=1)

            log_post += np.log(0.98 * L_sum + 0.02 / 60.0)
            n_inf += 0.5 if np.isnan(t_on_i) else 1.0

    # ---- Posterior weights ----
    log_post -= log_post.max()
    w = np.exp(log_post)
    w /= w.sum()

    E_m    = float(w @ E_FLAT)
    tau_m  = float(w @ TAU_FLAT)
    E_sd   = float(np.sqrt(w @ (E_FLAT - E_m)**2))
    tau_sd = float(np.sqrt(w @ (TAU_FLAT - tau_m)**2))

    # ---- State estimation per visit (corrected scores) ----
    x_arr      = np.full(n_visits, np.nan)
    x_sd_arr   = np.full(n_visits, np.nan)
    x_lo_arr   = np.full(n_visits, np.nan)
    x_q10_arr  = np.full(n_visits, np.nan)
    x_q90_arr  = np.full(n_visits, np.nan)
    x_plat_arr = np.full(n_visits, np.nan)
    k_m_arr    = np.full(n_visits, np.nan)
    x_from_on  = np.zeros(n_visits, dtype=float)

    ages = visits_sorted["age"].values.astype(float)

    for i in range(n_visits):
        on_i    = on_vals[i]
        off_i   = off_vals[i]
        t_on_i  = t_on_arr[i]
        t_off_i = t_off_arr[i]

        has_off = not np.isnan(off_i)
        treated = not np.isnan(on_i)

        if not ever_treated:
            x_arr[i] = x_q10_arr[i] = x_q90_arr[i] = off_i
            x_sd_arr[i] = 0.0
            x_lo_arr[i] = off_i
            x_from_on[i] = 0.0
            continue

        if not has_off and not treated:
            continue  # will be interpolated

        if has_off and not treated:
            x_arr[i] = x_q10_arr[i] = x_q90_arr[i] = off_i
            x_sd_arr[i] = 0.0
            x_lo_arr[i] = off_i
            x_from_on[i] = 0.0

        elif has_off and treated:
            if np.isnan(t_off_i):
                d2_arr_i = T_OFF_VALS
                w2_arr_i = T_OFF_W
            else:
                d2_arr_i = np.array([t_off_i])
                w2_arr_i = np.array([1.0])

            z_samples, z_weights = [], []
            for d2, w2 in zip(d2_arr_i, w2_arr_i):
                k_dec_d2 = _k_dec(np.array([d2]))[0]
                denom = np.where(1.0 - E_FLAT * k_dec_d2 > 0.01,
                                 1.0 - E_FLAT * k_dec_d2, 0.01)
                z_samples.append(off_i / denom)
                z_weights.append(w * w2)

            z_all = np.concatenate(z_samples)
            w_all = np.concatenate(z_weights)
            w_all /= w_all.sum()
            x_m = float(w_all @ z_all)
            x_s = float(np.sqrt(w_all @ (z_all - x_m)**2))
            idx_s   = np.argsort(z_all)
            cum     = np.cumsum(w_all[idx_s])
            zs      = z_all[idx_s]
            x_q10_arr[i] = float(zs[np.searchsorted(cum, 0.10)])
            x_q90_arr[i] = float(zs[np.searchsorted(cum, 0.90)])
            x_arr[i]    = x_m
            x_sd_arr[i] = x_s
            x_lo_arr[i] = off_i
            x_from_on[i] = 0.0

        else:  # has on, no off
            if np.isnan(t_on_i):
                d1_arr_i = T_ON
                w1 = np.ones(len(T_ON)) / len(T_ON)
            else:
                d1_arr_i = np.array([t_on_i])
                w1 = np.array([1.0])

            k_on_mat  = _k_on(d1_arr_i[np.newaxis, :], TAU_FLAT[:, np.newaxis])
            denom_mat = np.where(1.0 - E_FLAT[:, np.newaxis] * k_on_mat > 0.01,
                                 1.0 - E_FLAT[:, np.newaxis] * k_on_mat, 0.01)
            z_mat = on_i / denom_mat

            w2d  = (w[:, np.newaxis] * w1[np.newaxis, :])
            w2d /= w2d.sum()
            z_flat = z_mat.ravel()
            w_flat = w2d.ravel()
            x_m = float(w_flat @ z_flat)
            x_s = float(np.sqrt(w_flat @ (z_flat - x_m)**2))
            idx_s = np.argsort(z_flat)
            cum   = np.cumsum(w_flat[idx_s])
            zs    = z_flat[idx_s]
            x_q10_arr[i] = float(zs[np.searchsorted(cum, 0.10)])
            x_q90_arr[i] = float(zs[np.searchsorted(cum, 0.90)])
            x_arr[i]    = x_m
            x_sd_arr[i] = x_s
            x_lo_arr[i] = on_i
            x_from_on[i] = 1.0
            x_plat_arr[i] = on_i / (1.0 - E_m)
            k_m_arr[i]   = float(w @ k_on_mat.mean(axis=1))

    # ---- Interpolate visits with no on/off ----
    missing = np.isnan(x_arr)
    if missing.any():
        valid = ~missing
        if valid.sum() >= 2:
            x_arr[missing] = np.interp(ages[missing], ages[valid], x_arr[valid])
        elif valid.sum() == 1:
            x_arr[missing] = x_arr[valid][0]
        else:
            x_arr[missing] = default_off_med
        x_arr[missing] = np.clip(x_arr[missing], 0, 132)
        for arr in (x_lo_arr, x_q10_arr, x_q90_arr):
            arr[missing] = x_arr[missing]
        x_sd_arr[missing] = 0.0

    return pd.DataFrame({
        "x":         x_arr,
        "x_sd":      x_sd_arr,
        "x_lo":      x_lo_arr,
        "x_q10":     x_q10_arr,
        "x_q90":     x_q90_arr,
        "x_plat":    x_plat_arr,
        "k_m":       k_m_arr,
        "x_from_on": x_from_on,
        "E_m":       E_m,
        "E_sd":      E_sd,
        "tau_m":     tau_m,
        "tau_sd":    tau_sd,
        "n_inf":     n_inf,
    }, index=orig_index)


def response_states(
    X: pd.DataFrame,
    rater_factors: dict,
    default_off_med: float,
) -> pd.DataFrame:
    """Compute response-state features for all patients (joblib threads)."""
    X_sorted = X.sort_values(["patient_id", "age"])
    patient_ids = X_sorted["patient_id"].unique()

    def _one(pid):
        visits = X_sorted[X_sorted["patient_id"] == pid]
        return _posterior_and_states_one_patient(pid, visits, rater_factors, default_off_med)

    results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_one)(pid) for pid in patient_ids
    )
    return pd.concat(results).reindex(X.index)


# ---------------------------------------------------------------------------
# C. Patient-level trajectory features
# ---------------------------------------------------------------------------

def _ols_fit(ages: np.ndarray, vals: np.ndarray):
    """
    Return (slope, intercept) of OLS(vals ~ ages) using only finite pairs.
    Returns (nan, nan) if fewer than 2 finite points or all ages identical.
    """
    mask = np.isfinite(vals) & np.isfinite(ages)
    if mask.sum() < 2:
        return np.nan, np.nan
    a, v = ages[mask], vals[mask]
    if np.ptp(a) == 0:
        return np.nan, np.nan
    slope, intercept = np.polyfit(a, v, 1)
    return slope, intercept


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile."""
    idx = np.argsort(values)
    cw  = np.cumsum(weights[idx])
    cw /= cw[-1]
    return float(values[idx[np.searchsorted(cw, q)]])


def _expectile(
    base: np.ndarray,          # (n, m)  design matrix
    y: np.ndarray,             # (n,)    values to fit
    tau: float,
    n_iter: int = 8,
) -> np.ndarray:
    """
    Weighted-LS expectile of y at level tau, using design matrix base.
    Returns fitted values (n,).
    """
    pinv = np.linalg.pinv(base)
    fitted = base @ (pinv @ y)
    for _ in range(n_iter):
        resid = y - fitted
        wts   = np.where(resid > 0, tau, 1 - tau)
        W     = np.diag(wts)
        try:
            coef = np.linalg.solve(base.T @ W @ base, base.T @ W @ y)
        except np.linalg.LinAlgError:
            coef = pinv @ y
        fitted = base @ coef
    return fitted


def _ratchet(v: np.ndarray) -> np.ndarray:
    """Ratchet: v[i] = max(v[i], v[i-1]*1.02) applied left-to-right."""
    v = v.copy()
    for i in range(1, len(v)):
        if v[i] < v[i - 1]:
            v[i] = v[i - 1] * 1.02
    return v


def _poly_basis(u: np.ndarray, degree: int) -> np.ndarray:
    """Design matrix with columns (u/10)^1 ... (u/10)^degree, no intercept."""
    u10 = u / 10.0
    return np.column_stack([u10 ** k for k in range(1, degree + 1)])


def _fit_curve(base: np.ndarray, vals: np.ndarray):
    """Return (H, fitted) given design matrix and values."""
    pinv   = np.linalg.pinv(base)
    H      = base @ pinv
    fitted = H @ vals
    return H, fitted


def _adjusted_off_curve(
    base_all: np.ndarray,
    off_vals: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Fit cummax(off) curve on rows where off is not NaN, evaluate on all rows.
    Returns (fitted_all, n_off_measured).
    """
    mask = np.isfinite(off_vals)
    n_off = int(mask.sum())
    if n_off == 0:
        return np.full(len(off_vals), np.nan), 0
    base_sub = base_all[mask]
    cm_off   = np.maximum.accumulate(off_vals[mask])
    pinv_sub = np.linalg.pinv(base_sub)
    coef     = pinv_sub @ cm_off
    fitted   = base_all @ coef
    return fitted, n_off


def compute_features_one_patient(
    pid,
    visits_sorted: pd.DataFrame,
) -> pd.DataFrame:
    """Build all trajectory features for one patient (visits sorted by age)."""
    orig_index = visits_sorted.index
    n = len(visits_sorted)

    ages     = visits_sorted["age"].values.astype(float)
    age_diag = visits_sorted["age_at_diagnosis"].values.astype(float)
    on_c     = visits_sorted["on"].values.astype(float)
    off_c    = visits_sorted["off"].values.astype(float)
    x_vals   = visits_sorted["x"].values.astype(float)
    x_q10_v  = visits_sorted["x_q10"].values.astype(float)

    # x_q10: fallback to x where missing
    xq = np.where(np.isfinite(x_q10_v), x_q10_v, x_vals)

    feats = {}

    # ------------------------------------------------------------------ A. visit
    feats["sexM"]                 = visits_sorted["sexM"].values.astype(float)
    feats["age_at_diagnosis"]     = age_diag
    feats["age"]                  = ages
    feats["time_since_intake_on"] = visits_sorted["time_since_intake_on"].values.astype(float)
    feats["time_since_intake_off"]= visits_sorted["time_since_intake_off"].values.astype(float)
    feats["on"]                   = on_c
    feats["off"]                  = off_c

    cohort_raw = visits_sorted["cohort"].values
    feats["cohort"] = np.where(cohort_raw == "B", 1.0, 0.0)

    gene_map = {"No Mutation": 0, "LRRK2+": 1, "GBA+": 2, "OTHER+": 3}
    feats["gene"] = np.array([gene_map.get(str(g), -1) for g in visits_sorted["gene"].values],
                             dtype=float)

    feats["ysd"]          = ages - age_diag
    feats["d"]            = off_c - on_c
    feats["rater_factor"] = visits_sorted["rater_factor"].values.astype(float)

    # ------------------------------------------------------------------ B. patient context
    feats["n"]    = np.full(n, float(n))
    rank          = np.arange(n, dtype=float)
    feats["rank"] = rank
    feats["rel"]  = rank / max(n - 1, 1)

    first_age = ages[0]
    last_age  = ages[-1]
    feats["age_min"]   = np.full(n, ages.min())
    feats["age_max"]   = np.full(n, ages.max())
    feats["age_first"] = np.full(n, first_age)
    feats["age_last"]  = np.full(n, last_age)
    feats["age_c"]     = ages - first_age
    feats["span"]      = np.full(n, last_age - first_age)

    # age gaps
    age_prev = np.empty(n); age_prev[:] = np.nan
    age_prev[1:] = ages[:-1]
    feats["age_gap_prev"] = ages - age_prev

    age_next1 = np.empty(n); age_next1[:] = np.nan
    age_next1[:-1] = ages[1:]
    feats["age_gap_next1"] = age_next1 - ages

    age_next2 = np.empty(n); age_next2[:] = np.nan
    age_next2[:-2] = ages[2:]
    feats["age_gap_next2"] = age_next2 - ages

    for col, arr in [("off", off_c), ("on", on_c)]:
        finite_mask = np.isfinite(arr)
        feats[f"{col}_mean"] = np.full(n, np.nanmean(arr) if finite_mask.any() else np.nan)
        feats[f"{col}_min"]  = np.full(n, np.nanmin(arr)  if finite_mask.any() else np.nan)
        feats[f"{col}_max"]  = np.full(n, np.nanmax(arr)  if finite_mask.any() else np.nan)
        feats[f"{col}_std"]  = np.full(n, np.nanstd(arr)  if finite_mask.any() else np.nan)
        feats[f"{col}_first"]= np.full(n, arr[finite_mask][0]  if finite_mask.any() else np.nan)
        feats[f"{col}_last"] = np.full(n, arr[finite_mask][-1] if finite_mask.any() else np.nan)
        feats[f"{col}_n"]    = np.full(n, float(finite_mask.sum()))

        # shifts
        for sh, name in [(1, "m1"), (2, "m2"), (-1, "p1"), (-2, "p2")]:
            shifted = np.empty(n); shifted[:] = np.nan
            if sh > 0:
                shifted[sh:] = arr[:-sh]
            else:
                shifted[:sh] = arr[-sh:]
            feats[f"{col}_shift_{name}"] = shifted

        # last known forward (ffill) and backward (bfill)
        ffill = arr.copy()
        for i in range(1, n):
            if not np.isfinite(ffill[i]):
                ffill[i] = ffill[i - 1]
        bfill = arr.copy()
        for i in range(n - 2, -1, -1):
            if not np.isfinite(bfill[i]):
                bfill[i] = bfill[i + 1]
        feats[f"{col}_ffill"] = ffill
        feats[f"{col}_bfill"] = bfill

        # OLS trend
        slope, intercept = _ols_fit(ages, arr)
        feats[f"{col}_slope"]    = np.full(n, slope)
        feats[f"{col}_adjusted"] = (ages * slope + intercept) if np.isfinite(slope) else np.full(n, np.nan)

    # ------------------------------------------------------------------ C. target shape
    # u = age - age_at_diagnosis + 10  (use first_age - 0.9 if diag missing)
    diag0 = age_diag[0] if np.isfinite(age_diag[0]) else first_age - 0.9
    u     = ages - diag0 + 10.0
    feats["a_u"]     = u
    feats["a_adnan"] = np.full(n, float(not np.isfinite(age_diag[0])))

    degree = min(3, n)
    base   = _poly_basis(u, degree)

    # cummax of x
    cm_x  = np.maximum.accumulate(x_vals)
    H, a_cm = _fit_curve(base, cm_x)
    h_diag   = np.clip(np.diag(H), 0, 0.999)
    a_cmr    = _ratchet(np.maximum(a_cm, 0.0))

    # fitted x
    _, a_x  = _fit_curve(base, x_vals)
    a_xr    = _ratchet(np.maximum(a_x, 0.0))
    a_loo   = (a_x - h_diag * x_vals) / (1.0 - h_diag)

    # expectiles of x
    a_e7  = _expectile(base, x_vals, 0.7)
    a_e8  = _expectile(base, x_vals, 0.8)
    a_e9  = _expectile(base, x_vals, 0.9)
    a_e9r = _ratchet(np.maximum(a_e9, 0.0))

    # slope of a_cm curve (derivative w.r.t. u of the polynomial fit)
    # poly coef from OLS on base @ coef = a_cm
    coef_cm  = np.linalg.pinv(base) @ cm_x
    # derivative: sum k * coef[k-1] * (u/10)^(k-1) / 10  for k=1..degree
    a_sl     = np.zeros(n)
    for k in range(1, degree + 1):
        a_sl += k * coef_cm[k - 1] * (u / 10.0) ** (k - 1) / 10.0

    a_res    = x_vals - a_cm
    a_rescm  = cm_x   - a_cm

    feats["a_cm"]       = a_cm
    feats["a_cmr"]      = a_cmr
    feats["a_x"]        = a_x
    feats["a_xr"]       = a_xr
    feats["a_e7"]       = a_e7
    feats["a_e8"]       = a_e8
    feats["a_e9"]       = a_e9
    feats["a_e9r"]      = a_e9r
    feats["a_h"]        = h_diag
    feats["a_loo"]      = a_loo
    feats["a_sl"]       = a_sl
    feats["a_res"]      = a_res
    feats["a_rescm"]    = a_rescm

    # scalar summaries repeated across patient
    feats["a_cm_first"] = np.full(n, a_cm[0])
    feats["a_cm_last"]  = np.full(n, a_cm[-1])
    feats["a_sl_last"]  = np.full(n, a_sl[-1])
    feats["a_x_first"]  = np.full(n, a_x[0])
    feats["a_x_last"]   = np.full(n, a_x[-1])
    feats["a_e9_last"]  = np.full(n, a_e9[-1])

    # lower-degree fits of cm
    base2 = _poly_basis(u, min(2, n))
    _, a_cm2 = _fit_curve(base2, cm_x)
    feats["a_cm2"] = a_cm2

    base1 = _poly_basis(u, 1)
    _, a_cm1 = _fit_curve(base1, cm_x)
    feats["a_cm1"] = a_cm1

    # off-only cummax curve (fit on off-visits, evaluate on all)
    a_off_fitted, n_off = _adjusted_off_curve(base, off_c)
    a_offr = _ratchet(np.maximum(a_off_fitted, 0.0))
    feats["a_off"]  = a_off_fitted
    feats["a_offr"] = a_offr
    feats["a_offn"] = np.full(n, float(n_off))

    # weighted fit: weight 1 if off measured, 0.35 otherwise
    w_cm = np.where(np.isfinite(off_c), 1.0, 0.35)
    W_cm = np.diag(w_cm)
    try:
        coef_cmw = np.linalg.solve(base.T @ W_cm @ base, base.T @ W_cm @ cm_x)
    except np.linalg.LinAlgError:
        coef_cmw = np.linalg.pinv(base) @ cm_x
    feats["a_cmw"] = base @ coef_cmw

    feats["a_cm_over_u"] = np.where(u != 0, a_cm / u, np.nan)

    # ------------------------------------------------------------------ D. same with x_q10
    cm_xq  = np.maximum.accumulate(xq)
    _, a_cm_q10  = _fit_curve(base, cm_xq)
    a_cmr_q10    = _ratchet(np.maximum(a_cm_q10, 0.0))
    a_e9_q10     = _expectile(base, xq, 0.9)
    _, a_x_q10   = _fit_curve(base, xq)

    feats["a_cm_q10"]  = a_cm_q10
    feats["a_cmr_q10"] = a_cmr_q10
    feats["a_e9_q10"]  = a_e9_q10
    feats["a_x_q10"]   = a_x_q10

    # Build result DataFrame
    result = pd.DataFrame({k: v for k, v in feats.items()}, index=orig_index)
    # Replace inf with NaN
    result.replace([np.inf, -np.inf], np.nan, inplace=True)
    return result


def compute_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all patient-level trajectory features for all patients in X.
    X must already contain rater-corrected on/off and response_states columns.
    """
    X_sorted    = X.sort_values(["patient_id", "age"])
    patient_ids = X_sorted["patient_id"].unique()

    def _one(pid):
        visits = X_sorted[X_sorted["patient_id"] == pid]
        return compute_features_one_patient(pid, visits)

    results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_one)(pid) for pid in patient_ids
    )
    return pd.concat(results).reindex(X.index)


# ---------------------------------------------------------------------------
# E. Bayesian line-model features (bayes_features)
# ---------------------------------------------------------------------------

# Bayes grid: coarser E/tau grid
_BY_E_GRID   = np.arange(0.30, 0.761, 0.02)
_BY_TAU_GRID = np.linspace(0.6, 3.0, 11)
_BY_EG, _BY_TG = np.meshgrid(_BY_E_GRID, _BY_TAU_GRID, indexing="ij")
BY_E_FLAT   = _BY_EG.ravel()
BY_TAU_FLAT = _BY_TG.ravel()

# Log prior over Bayes (E, tau)
_by_a  = np.maximum(BY_E_FLAT - 0.295, 1e-6)
_by_pE = _by_a**3 * np.exp(-_by_a / 0.042)
_by_pE = _by_pE / _by_pE.max()
_by_pT = np.exp(-0.5 * ((BY_TAU_FLAT - 1.48) / 0.36) ** 2)
BY_LOG_PRIOR = np.log((_by_pE + 2e-4) * (_by_pT + 1e-3))
BY_LOG_PRIOR -= BY_LOG_PRIOR.max()

# Slope candidates
BY_B_VALS = np.arange(0.8, 3.21, 0.2)

# Delay priors for Bayes
BY_T_ON_VALS = np.array([0.3, 0.6, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0, 2.3, 2.7, 3.3, 4.2])
BY_T_ON_W    = np.ones(12) / 12.0

BY_T_OFF_VALS_B = np.array([99.0, 10.0, 11.4, 12.3])
BY_T_OFF_W_B    = np.array([16.0, 3.0,  3.0,  3.0]) / 25.0

# Diagnostic delay (age_at_diagnosis missing)
BY_DIAGDEL_VALS = np.array([0.1, 0.5, 1.2, 3.0])
BY_DIAGDEL_W    = np.array([0.25, 0.3, 0.25, 0.2])

# Bayes hyperparameters
BY_HALF    = 0.5
BY_SLACK   = 0.008
BY_EPS     = 0.02
BY_N_DRAWS = 256


def _by_sd_vec(r: np.ndarray) -> np.ndarray:
    """Vectorised noise std: sqrt(4 + 2*clip(r, 0, 30))."""
    return np.sqrt(4.0 + 2.0 * np.clip(r, 0.0, 30.0))


def _by_visit_intervals(
    on_raw: float, off_raw: float,
    t_on: float, t_off: float,
    f: float,
    E_arr: np.ndarray, tau_arr: np.ndarray,
):
    """
    Build (weight, lo, hi) components for one visit.
    Returns (vtype, w_arr, lo_mat, hi_mat).
    Type 0: lo_mat/hi_mat shape (1, 1) with scalar values, couple-independent.
    Types 1/2: lo_mat/hi_mat shape (n_comps, nk).
    """
    nk = len(E_arr)
    treated = np.isfinite(on_raw)

    if not treated:
        # type 0: untreated, off constrains Z directly
        lo = (off_raw - 0.5) / f - BY_SLACK * off_raw if off_raw > 0 else -np.inf
        hi = (off_raw + 0.5) / f + BY_SLACK * off_raw
        return 0, np.array([1.0]), np.array([[lo]]), np.array([[hi]])

    if np.isnan(t_on):
        t_on_c, w_on_c = BY_T_ON_VALS, BY_T_ON_W
    else:
        t_on_c, w_on_c = np.array([t_on]), np.array([1.0])

    has_off = np.isfinite(off_raw) and off_raw > 0

    if not has_off:
        # type 1: on only
        n_c = len(t_on_c)
        lo_mat = np.empty((n_c, nk))
        hi_mat = np.empty((n_c, nk))
        for ci, (t1, _) in enumerate(zip(t_on_c, w_on_c)):
            q  = 1.0 - E_arr * _k_on(np.full(nk, t1), tau_arr)
            qs = np.where(q > 1e-6, q, 1e-6)
            hi_num = (on_raw + 0.5) / f + BY_HALF + BY_SLACK * on_raw
            lo_mat[ci] = (((on_raw - 0.5) / f - BY_HALF - BY_SLACK * on_raw) / qs
                          if on_raw > 0 else np.full(nk, -np.inf))
            hi_mat[ci] = hi_num / qs
        return 1, w_on_c, lo_mat, hi_mat

    # type 2: on + off
    if np.isnan(t_off):
        t_off_c, w_off_c = BY_T_OFF_VALS_B, BY_T_OFF_W_B
    else:
        t_off_c, w_off_c = np.array([t_off]), np.array([1.0])

    comps_w, comps_lo, comps_hi = [], [], []
    for t1, w1 in zip(t_on_c, w_on_c):
        q  = 1.0 - E_arr * _k_on(np.full(nk, t1), tau_arr)
        qs = np.where(q > 1e-6, q, 1e-6)
        lo_on = (((on_raw - 0.5) / f - BY_HALF - BY_SLACK * on_raw) / qs
                 if on_raw > 0 else np.full(nk, -np.inf))
        hi_on = ((on_raw + 0.5) / f + BY_HALF + BY_SLACK * on_raw) / qs
        for t2, w2 in zip(t_off_c, w_off_c):
            kd = float(_k_dec(np.array([t2]))[0])
            h2 = BY_HALF if kd != 0.0 else 0.0
            qd = np.where((1.0 - E_arr * kd) > 1e-6, 1.0 - E_arr * kd, 1e-6)
            lo_off = ((off_raw - 0.5) / f - h2 - BY_SLACK * off_raw) / qd
            hi_off = ((off_raw + 0.5) / f + h2 + BY_SLACK * off_raw) / qd
            comps_w.append(w1 * w2)
            comps_lo.append(np.maximum(lo_on, lo_off))
            comps_hi.append(np.minimum(hi_on, hi_off))
    return 2, np.array(comps_w), np.stack(comps_lo), np.stack(comps_hi)


def _by_G_table(
    r_vals: np.ndarray,
    vtype: int,
    w_arr: np.ndarray,
    lo_mat: np.ndarray,
    hi_mat: np.ndarray,
) -> np.ndarray:
    """
    Compute G[r, k] = sum_c w_c*(Phi((hi_ck-r)/sd(r)) - Phi((lo_ck-r)/sd(r)))
    where hi_ck > lo_ck, else 0.  Returns shape (n_r, nk) or (n_r, 1) for type-0.
    """
    sd_r = _by_sd_vec(r_vals.astype(float))   # (n_r,)

    if vtype == 0:
        lo_s = float(lo_mat[0, 0])
        hi_s = float(hi_mat[0, 0])
        g = (scipy.special.ndtr((hi_s - r_vals[:, np.newaxis]) / sd_r[:, np.newaxis])
             - scipy.special.ndtr((lo_s - r_vals[:, np.newaxis]) / sd_r[:, np.newaxis]))
        return g  # (n_r, 1)

    # types 1 and 2: lo_mat/hi_mat are (n_c, nk)
    r3   = r_vals[:, np.newaxis, np.newaxis]   # (n_r, 1, 1)
    sd3  = sd_r[:, np.newaxis, np.newaxis]     # (n_r, 1, 1)
    lo3  = lo_mat[np.newaxis, :, :]            # (1, n_c, nk)
    hi3  = hi_mat[np.newaxis, :, :]            # (1, n_c, nk)
    valid = hi3 > lo3
    phi_diff = np.where(
        valid,
        scipy.special.ndtr((hi3 - r3) / sd3) - scipy.special.ndtr((lo3 - r3) / sd3),
        0.0,
    )  # (n_r, n_c, nk)
    return (w_arr[np.newaxis, :, np.newaxis] * phi_diff).sum(axis=1)  # (n_r, nk)


def bayes_features_one_patient(
    pid,
    visits_all: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute Bayesian line-model features for one patient (fully vectorised).
    Visits without on or off keep NaN features. Returns all-NaN if fewer than
    2 scored visits. Patient never treated -> single fictitious couple,
    by_E/tau summaries = NaN.
    """
    orig_index = visits_all.index
    n_all      = len(visits_all)
    ages_all   = visits_all["age"].values.astype(float)

    NAN_COLS = [
        "by_T", "by_T_sd", "by_T_q10", "by_T_q90",
        "by_z", "by_z_sd", "by_c",
        "by_T2", "by_T2_sd", "by_T2_q10", "by_T2_q90",
        "by_z2", "by_z2_sd", "by_c2",
        "by12_T", "by12_ecart",
        "by_L", "by_L_sd",
        "by_E", "by_E_sd", "by_tau", "by_tau_sd",
        "by_b", "by_b_sd", "by_a0_sd", "by_nk", "by_ev",
    ]

    def _nan_result():
        return pd.DataFrame(
            {c: np.full(n_all, np.nan) for c in NAN_COLS}, index=orig_index
        )

    on_raw_all  = visits_all["on"].values.astype(float)  * visits_all["rater_factor"].values.astype(float)
    off_raw_all = visits_all["off"].values.astype(float) * visits_all["rater_factor"].values.astype(float)
    has_score   = np.isfinite(on_raw_all) | np.isfinite(off_raw_all)
    sel_idx     = np.where(has_score)[0]

    if len(sel_idx) < 2:
        return _nan_result()

    ages_sel  = ages_all[sel_idx]
    on_sel    = on_raw_all[sel_idx]
    off_sel   = off_raw_all[sel_idx]
    t_on_sel  = visits_all["time_since_intake_on"].values.astype(float)[sel_idx]
    t_off_sel = visits_all["time_since_intake_off"].values.astype(float)[sel_idx]
    rf_sel    = visits_all["rater_factor"].values.astype(float)[sel_idx]

    n_sel   = len(sel_idx)
    age1    = ages_sel[0]
    age_rel = ages_sel - age1

    n_et             = len(BY_E_FLAT)
    ever_treated_sel = np.any(np.isfinite(on_sel))

    # ------------------------------------------------------------------ 1. intervals per visit
    visit_intervals = []
    type2_mask = np.zeros(n_sel, dtype=bool)

    for i in range(n_sel):
        vtype, w_arr, lo_mat, hi_mat = _by_visit_intervals(
            on_sel[i], off_sel[i], t_on_sel[i], t_off_sel[i], rf_sel[i],
            BY_E_FLAT, BY_TAU_FLAT,
        )
        visit_intervals.append((vtype, w_arr, lo_mat, hi_mat))
        if vtype == 2:
            type2_mask[i] = True

    # ------------------------------------------------------------------ 2. filter couples
    if type2_mask.any():
        count_valid = np.zeros(n_et, dtype=int)
        for i in np.where(type2_mask)[0]:
            vtype, w_arr, lo_mat, hi_mat = visit_intervals[i]
            has_valid = (hi_mat > lo_mat).any(axis=0)  # (nk,)
            count_valid += has_valid.astype(int)
        keep_mask = count_valid >= count_valid.max()
    else:
        keep_mask = np.ones(n_et, dtype=bool)

    if ever_treated_sel:
        lp_sub = BY_LOG_PRIOR[keep_mask]
        keep_mask &= (BY_LOG_PRIOR >= lp_sub.max() - 9.0)

    kept_idx = np.where(keep_mask)[0]
    nk       = len(kept_idx)
    E_kept   = BY_E_FLAT[kept_idx]
    tau_kept = BY_TAU_FLAT[kept_idx]
    lp_kept  = BY_LOG_PRIOR[kept_idx] if ever_treated_sel else np.zeros(nk)
    fictitious = not ever_treated_sel

    # ------------------------------------------------------------------ 3. log-weight table
    zhi = -np.inf
    for vtype, w_arr, lo_mat, hi_mat in visit_intervals:
        valid = hi_mat > lo_mat
        if valid.any():
            zhi = max(zhi, float(hi_mat[valid].max()))
    if not np.isfinite(zhi):
        zhi = 60.0

    r_min  = -12
    r_max  = int(min(140, zhi + 12))
    r_vals = np.arange(r_min, r_max + 1)   # (n_r,)
    n_r    = len(r_vals)

    a_vals  = r_vals.copy()
    b_vals  = BY_B_VALS
    n_a, n_b = len(a_vals), len(b_vals)
    n_lines  = n_a * n_b

    log_b_prior = -0.5 * ((b_vals - 2.2) / 0.5) ** 2   # (n_b,)

    # L matrix: (n_a, n_b, n_sel)
    L_mat = (
        a_vals[:, np.newaxis, np.newaxis]
        + b_vals[np.newaxis, :, np.newaxis] * age_rel[np.newaxis, np.newaxis, :]
    )
    # R clipped to valid r_vals range for indexing
    R_mat = np.round(L_mat).astype(int).clip(r_min, r_max)  # (n_a, n_b, n_sel)

    # log_w: (n_a, n_b, nk)
    log_w = np.broadcast_to(
        log_b_prior[np.newaxis, :, np.newaxis] + lp_kept[np.newaxis, np.newaxis, :],
        (n_a, n_b, nk),
    ).copy()

    for i in range(n_sel):
        vtype, w_arr, lo_mat_i, hi_mat_i = visit_intervals[i]
        lo_k = lo_mat_i if vtype == 0 else lo_mat_i[:, kept_idx]
        hi_k = hi_mat_i if vtype == 0 else hi_mat_i[:, kept_idx]

        # G_table: (n_r, nk) or (n_r, 1) for type-0
        G_table = _by_G_table(r_vals, vtype, w_arr, lo_k, hi_k)

        # R_idx: 0-based index into r_vals
        R_idx   = R_mat[:, :, i] - r_min    # (n_a, n_b)
        g_visit = G_table[R_idx, :]          # (n_a, n_b, nk or 1)
        log_w  += np.log(0.98 * g_visit + 0.02 * 0.001)

    log_w_flat = log_w.reshape(n_lines, nk).ravel()
    lw_max     = log_w_flat.max()
    W_flat     = np.exp(log_w_flat - lw_max)
    W_flat    /= W_flat.sum()
    ev         = (lw_max + np.log(np.exp(log_w_flat - lw_max).sum())) / n_sel

    # ------------------------------------------------------------------ 4. summaries
    W_mat   = W_flat.reshape(n_lines, nk)
    W_lines = W_mat.sum(axis=1)   # (n_lines,)
    W_coupl = W_mat.sum(axis=0)   # (nk,)

    a_idx_l  = np.arange(n_lines) // n_b
    b_idx_l  = np.arange(n_lines) %  n_b
    a_flat_l = a_vals[a_idx_l].astype(float)
    b_flat_l = b_vals[b_idx_l]

    by_b_m   = float(W_lines @ b_flat_l)
    by_b_sd  = float(np.sqrt(W_lines @ (b_flat_l - by_b_m)**2))
    a_mean   = float(W_lines @ a_flat_l)
    by_a0_sd = float(np.sqrt(W_lines @ (a_flat_l - a_mean)**2))

    if fictitious:
        by_E_m = by_E_sd = by_tau_m = by_tau_sd = np.nan
    else:
        by_E_m    = float(W_coupl @ E_kept)
        by_E_sd   = float(np.sqrt(W_coupl @ (E_kept - by_E_m)**2))
        by_tau_m  = float(W_coupl @ tau_kept)
        by_tau_sd = float(np.sqrt(W_coupl @ (tau_kept - by_tau_m)**2))

    L_full      = L_mat.reshape(n_lines, n_sel)
    by_L_sel    = W_lines @ L_full
    by_L_sd_sel = np.sqrt(np.maximum(W_lines @ L_full**2 - by_L_sel**2, 0.0))

    # ------------------------------------------------------------------ 5. scenarios (vectorised)
    cum_W    = np.cumsum(W_flat)
    draw_idx = np.searchsorted(cum_W, (np.arange(BY_N_DRAWS) + 0.5) / BY_N_DRAWS)
    draw_idx = np.clip(draw_idx, 0, len(W_flat) - 1)

    draw_line = np.clip(draw_idx // nk, 0, n_lines - 1)
    draw_coup = np.clip(draw_idx %  nk, 0, nk - 1)
    draw_a    = a_vals[draw_line // n_b]
    draw_b    = b_vals[draw_line %  n_b]
    draw_kidx = kept_idx[draw_coup]   # index into BY_E_FLAT

    # L / R for all draws and selected visits
    L_draws = draw_a[:, np.newaxis] + draw_b[:, np.newaxis] * age_rel[np.newaxis, :]
    R_draws = np.round(L_draws).astype(int)   # (n_draws, n_sel)

    # Z � vectorised over draws, loop over visits only (n_sel iterations)
    Z_draws = np.zeros((BY_N_DRAWS, n_sel))
    for i in range(n_sel):
        vtype, w_arr, lo_mat_i, hi_mat_i = visit_intervals[i]
        rr    = R_draws[:, i].astype(float)           # (n_draws,)
        sd_rr = _by_sd_vec(rr)                        # (n_draws,)

        if vtype == 0:
            lo_s = float(lo_mat_i[0, 0])
            hi_s = float(hi_mat_i[0, 0])
            # Z = clipped rr (single component)
            Z_draws[:, i] = np.clip(rr, max(lo_s, 0.0), max(hi_s, 0.0))
        else:
            # lo_d/hi_d: (n_draws, n_c) � pick couple dimension via draw_kidx
            lo_d    = lo_mat_i[:, draw_kidx].T   # (n_draws, n_c)
            hi_d    = hi_mat_i[:, draw_kidx].T   # (n_draws, n_c)
            valid_d = hi_d > lo_d
            sd3     = sd_rr[:, np.newaxis]
            rr3     = rr[:, np.newaxis]
            phi_diff = np.where(
                valid_d,
                scipy.special.ndtr((hi_d - rr3) / sd3)
                - scipy.special.ndtr((lo_d - rr3) / sd3),
                0.0,
            )  # (n_draws, n_c)
            p_comp = w_arr[np.newaxis, :] * phi_diff + 1e-12 / len(w_arr)
            p_tot  = p_comp.sum(axis=1, keepdims=True)
            lo_clip = np.maximum(lo_d, 0.0)
            hi_clip = np.maximum(hi_d, 0.0)
            z_comp  = np.clip(rr3, lo_clip, hi_clip)
            Z_draws[:, i] = (p_comp * z_comp).sum(axis=1) / p_tot[:, 0]

    # C = max(R, cummax(Z)) � vectorised
    Z_cm    = np.maximum.accumulate(Z_draws, axis=1)
    C_draws = np.maximum(R_draws.astype(float), Z_cm)


    # ------------------------------------------------------------------ 5b. stochastic Z2 (same draws/couples)
    rng2 = np.random.default_rng(12345)
    Z2_draws = np.zeros((BY_N_DRAWS, n_sel))
    for i in range(n_sel):
        vtype, w_arr, lo_mat_i, hi_mat_i = visit_intervals[i]
        rr    = R_draws[:, i].astype(float)   # (n_draws,)
        sd_rr = _by_sd_vec(rr)               # (n_draws,)

        if vtype == 0:
            # single component: draw from truncated normal
            lo_s = float(lo_mat_i[0, 0])
            hi_s = float(hi_mat_i[0, 0])
            lo_c = max(lo_s, 0.0)
            hi_c = max(hi_s, 0.0)
            u_lo = scipy.special.ndtr((lo_c - rr) / sd_rr)
            u_hi = scipy.special.ndtr((hi_c - rr) / sd_rr)
            u_lo = np.clip(u_lo, 0.0, 1.0 - 1e-12)
            u_hi = np.clip(u_hi, u_lo + 1e-12, 1.0)
            v    = rng2.uniform(u_lo, u_hi)
            Z2_draws[:, i] = np.clip(rr + sd_rr * scipy.special.ndtri(v), lo_c, hi_c)
        else:
            # pick one component per draw proportionally to p, then draw from truncated normal
            lo_d    = lo_mat_i[:, draw_kidx].T   # (n_draws, n_c)
            hi_d    = hi_mat_i[:, draw_kidx].T
            valid_d = hi_d > lo_d
            sd3     = sd_rr[:, np.newaxis]
            rr3     = rr[:, np.newaxis]
            phi_diff = np.where(
                valid_d,
                scipy.special.ndtr((hi_d - rr3) / sd3)
                - scipy.special.ndtr((lo_d - rr3) / sd3),
                0.0,
            )  # (n_draws, n_c)
            p_comp = w_arr[np.newaxis, :] * phi_diff + 1e-12 / len(w_arr)
            p_cum  = np.cumsum(p_comp, axis=1)
            p_cum /= p_cum[:, -1:]
            u_sel  = rng2.random(BY_N_DRAWS)                   # (n_draws,)
            c_sel  = np.argmax(p_cum >= u_sel[:, np.newaxis], axis=1)  # (n_draws,)
            lo_sel = lo_d[np.arange(BY_N_DRAWS), c_sel]       # (n_draws,)
            hi_sel = hi_d[np.arange(BY_N_DRAWS), c_sel]
            lo_c   = np.maximum(lo_sel, 0.0)
            hi_c   = np.maximum(hi_sel, 0.0)
            u_lo = scipy.special.ndtr((lo_c - rr) / sd_rr)
            u_hi = scipy.special.ndtr((hi_c - rr) / sd_rr)
            u_lo = np.clip(u_lo, 0.0, 1.0 - 1e-12)
            u_hi = np.clip(u_hi, u_lo + 1e-12, 1.0)
            v    = rng2.uniform(u_lo, u_hi)
            Z2_draws[:, i] = np.clip(rr + sd_rr * scipy.special.ndtri(v), lo_c, hi_c)

    Z2_cm    = np.maximum.accumulate(Z2_draws, axis=1)
    C2_draws = np.maximum(R_draws.astype(float), Z2_cm)


    # F curves � all 128 draws at once via H^T matrix multiply
    age_diag_all = visits_all["age_at_diagnosis"].values.astype(float)
    diag_known   = np.isfinite(age_diag_all)
    diag_mean    = float(np.nanmean(age_diag_all)) if diag_known.any() else np.nan
    diag_missing = not diag_known.any()

    def _f_draws_for_u(u_s: np.ndarray, C_mat: np.ndarray) -> np.ndarray:
        deg  = min(3, len(u_s))
        base = _poly_basis(u_s, deg)
        H    = base @ np.linalg.pinv(base)        # (n_sel, n_sel)
        F    = np.maximum(C_mat @ H.T, 0.0)       # (n_draws, n_sel)
        for d in range(BY_N_DRAWS):
            F[d] = _ratchet(F[d])
        return F

    if not diag_missing:
        u_sel_arr = ages_sel - diag_mean + 10.0
        F_draws  = _f_draws_for_u(u_sel_arr, C_draws)
        F2_draws = _f_draws_for_u(u_sel_arr, C2_draws)
    else:
        F_draws  = np.zeros((BY_N_DRAWS, n_sel))
        F2_draws = np.zeros((BY_N_DRAWS, n_sel))
        for y_del, w_del in zip(BY_DIAGDEL_VALS, BY_DIAGDEL_W):
            u_del = ages_sel - age1 + y_del + 10.0
            F_draws  += w_del * _f_draws_for_u(u_del, C_draws)
            F2_draws += w_del * _f_draws_for_u(u_del, C2_draws)

    T_mean  = F_draws.mean(axis=0)
    T_sd    = F_draws.std(axis=0)
    T_q10   = np.percentile(F_draws, 10, axis=0)
    T_q90   = np.percentile(F_draws, 90, axis=0)
    z_mean  = Z_draws.mean(axis=0)
    z_sd    = Z_draws.std(axis=0)
    c_mean  = C_draws.mean(axis=0)
    T2_mean = F2_draws.mean(axis=0)
    T2_sd   = F2_draws.std(axis=0)
    T2_q10  = np.percentile(F2_draws, 10, axis=0)
    T2_q90  = np.percentile(F2_draws, 90, axis=0)
    z2_mean = Z2_draws.mean(axis=0)
    z2_sd   = Z2_draws.std(axis=0)
    c2_mean = C2_draws.mean(axis=0)

    # ------------------------------------------------------------------ assemble
    # NaN for all rows; fill only the scored visits (no interpolation)
    result = pd.DataFrame(
        {c: np.full(n_all, np.nan) for c in NAN_COLS}, index=orig_index
    )
    si = orig_index[sel_idx]
    result.loc[si, "by_T"]     = T_mean
    result.loc[si, "by_T_sd"]  = T_sd
    result.loc[si, "by_T_q10"] = T_q10
    result.loc[si, "by_T_q90"] = T_q90
    result.loc[si, "by_z"]        = z_mean
    result.loc[si, "by_z_sd"]     = z_sd
    result.loc[si, "by_c"]        = c_mean
    result.loc[si, "by_T2"]       = T2_mean
    result.loc[si, "by_T2_sd"]    = T2_sd
    result.loc[si, "by_T2_q10"]   = T2_q10
    result.loc[si, "by_T2_q90"]   = T2_q90
    result.loc[si, "by_z2"]       = z2_mean
    result.loc[si, "by_z2_sd"]    = z2_sd
    result.loc[si, "by_c2"]       = c2_mean
    result.loc[si, "by12_T"]      = (T_mean + T2_mean) / 2.0
    result.loc[si, "by12_ecart"]  = T2_mean - T_mean
    result.loc[si, "by_L"]        = by_L_sel
    result.loc[si, "by_L_sd"]  = by_L_sd_sel
    result["by_E"]     = by_E_m
    result["by_E_sd"]  = by_E_sd
    result["by_tau"]   = by_tau_m
    result["by_tau_sd"]= by_tau_sd
    result["by_b"]     = by_b_m
    result["by_b_sd"]  = by_b_sd
    result["by_a0_sd"] = by_a0_sd
    result["by_nk"]    = float(nk)
    result["by_ev"]    = float(ev)
    result.replace([np.inf, -np.inf], np.nan, inplace=True)
    return result

def bayes_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Bayesian line-model features for all patients in X.
    Process-based parallelism; patients are batched (8 batches per CPU core)
    to amortise joblib overhead.
    X must already have rater-corrected on/off and rater_factor column.
    """
    import multiprocessing
    n_cpu     = max(1, multiprocessing.cpu_count())
    n_batches = n_cpu * 8

    X_sorted    = X.sort_values(["patient_id", "age"])
    patient_ids = X_sorted["patient_id"].unique()

    batches = [patient_ids[i::n_batches] for i in range(n_batches)]
    batches = [b for b in batches if len(b) > 0]

    def _batch(pids):
        parts = []
        for pid in pids:
            visits = X_sorted[X_sorted["patient_id"] == pid]
            parts.append(bayes_features_one_patient(pid, visits))
        return pd.concat(parts)

    results = Parallel(n_jobs=-1)(delayed(_batch)(b) for b in batches)
    return pd.concat(results).reindex(X.index)



# ---------------------------------------------------------------------------
# D. Patient-level smoothing of predictions
# ---------------------------------------------------------------------------

def smooth_predictions(
    preds: np.ndarray,
    X: pd.DataFrame,
    u_col: np.ndarray,
) -> np.ndarray:
    """
    For each patient with >= 2 visits: p_lisse = 0.2*p + 0.8*(H @ p),
    then max(·, 0), then ratchet. Visits sorted by age, original order restored.
    """
    out = preds.copy()
    X_sorted = X.sort_values(["patient_id", "age"])

    for pid in X_sorted["patient_id"].unique():
        mask_pid = X_sorted["patient_id"] == pid
        idx      = X_sorted.index[mask_pid]
        if len(idx) < 2:
            continue

        ages_p = X_sorted.loc[idx, "age"].values.astype(float)
        u_p    = u_col[X.index.get_indexer(idx)]
        p_p    = preds[X.index.get_indexer(idx)]

        n_p    = len(idx)
        degree = min(3, n_p)
        base   = _poly_basis(u_p, degree)
        H, _   = _fit_curve(base, p_p)

        p_lisse = 0.2 * p_p + 0.8 * (H @ p_p)
        p_lisse = np.maximum(p_lisse, 0.0)
        p_lisse = _ratchet(p_lisse)

        orig_pos = X.index.get_indexer(idx)
        out[orig_pos] = p_lisse

    return out


# ---------------------------------------------------------------------------
# 2. Estimator
# ---------------------------------------------------------------------------

class TrajectoryRegressor(RegressorMixin, BaseEstimator):
    """
    Ensemble of 5 HistGradientBoostingRegressor (seeds 0–4) with integrated
    rater correction, treatment-response states, trajectory features, and
    per-patient prediction smoothing.
    Accepts raw columns and handles all preprocessing internally.
    """

    def __init__(
        self,
        learning_rate: float = 0.02,
        max_iter: int = 1600,
        max_leaf_nodes: int = 63,
        min_samples_leaf: int = 30,
        l2_regularization: float = 1.0,
        max_features: float = 0.5,
    ):
        self.learning_rate    = learning_rate
        self.max_iter         = max_iter
        self.max_leaf_nodes   = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization= l2_regularization
        self.max_features     = max_features

    # ------------------------------------------------------------------
    def _build_features(self, X: pd.DataFrame, fitting: bool = False) -> pd.DataFrame:
        """
        Full preprocessing pipeline:
          1. Rater correction.
          2. Response-state features.
          3. Trajectory features (A–D).
          3b. Bayesian line-model features.
          3c. Derived features (zb, a_*_bz, by_T_minus_cmr, by_L_minus_z).
          4. Drop identity columns.
          5. Encode categoricals with stable vocabulary.
        """
        X = X.copy()

        # 1. Rater correction (also adds rater_factor column)
        X = self.rater_corrector_.transform(X)

        # 2. Response states
        states = response_states(X, self.rater_corrector_.factors_, self.off_med_)
        for col in states.columns:
            X[col] = states[col].values

        # 3. Trajectory features — replaces per-visit columns + adds many new ones
        traj = compute_features(X)
        for col in traj.columns:
            X[col] = traj[col].values

        # 3b. Bayesian line-model features
        bfeats = bayes_features(X)
        for col in bfeats.columns:
            X[col] = bfeats[col].values

        # 3c. Derived features from bayes + trajectory
        # zb = by_z filled with x where missing, clipped to [0, 132]
        zb = X["by_z"].values.copy()
        x_vals_cur = X["x"].values.astype(float)
        zb = np.where(np.isfinite(zb), zb, x_vals_cur)
        zb = np.clip(zb, 0, 132)
        X["zb"] = zb

        # Recompute a_cm, a_cmr, a_e9, a_x on zb per patient (suffix _bz)
        X_sorted_bz = X.sort_values(["patient_id", "age"])
        bz_cm   = np.full(len(X), np.nan)
        bz_cmr  = np.full(len(X), np.nan)
        bz_e9   = np.full(len(X), np.nan)
        bz_x    = np.full(len(X), np.nan)
        for pid in X_sorted_bz["patient_id"].unique():
            pidx = X_sorted_bz.index[X_sorted_bz["patient_id"] == pid]
            pos  = X.index.get_indexer(pidx)
            u_p  = X.loc[pidx, "a_u"].values.astype(float)
            zb_p = zb[pos]
            n_p  = len(pos)
            deg  = min(3, n_p)
            base_p = _poly_basis(u_p, deg)
            cm_zb  = np.maximum.accumulate(zb_p)
            _, acm   = _fit_curve(base_p, cm_zb)
            _, axv   = _fit_curve(base_p, zb_p)
            ae9v = _expectile(base_p, zb_p, 0.9)
            bz_cm[pos]  = acm
            bz_cmr[pos] = _ratchet(np.maximum(acm, 0.0))
            bz_e9[pos]  = ae9v
            bz_x[pos]   = axv
        X["a_cm_bz"]  = bz_cm
        X["a_cmr_bz"] = bz_cmr
        X["a_e9_bz"]  = bz_e9
        X["a_x_bz"]   = bz_x
        X["by_T_minus_cmr"] = X["by_T"].values - bz_cmr
        X["by_L_minus_z"]   = X["by_L"].values - X["by_z"].values

        # 4. Drop identity columns
        for col in ["Index", "patient_id", "ledd", "rater_id"]:
            if col in X.columns:
                X = X.drop(columns=[col])

        # 5. Encode categoricals (cohort and gene are already numeric after traj)
        # rater_id was dropped; only cohort/gene remain as potential cats
        for col in ["cohort", "gene"]:
            if col not in X.columns:
                continue
            if fitting:
                cat = pd.Categorical(X[col])
                self.cat_categories_[col] = cat.categories
                codes = np.array(cat.codes, dtype=float)
            else:
                codes = pd.Categorical(X[col],
                                       categories=self.cat_categories_[col]).codes.astype(float)
            codes = codes.copy()
            codes[codes == -1] = np.nan
            X[col] = codes

        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        return X

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)

        self.rater_corrector_ = RaterCorrector()
        self.rater_corrector_.fit(X, y)

        off_vals = pd.to_numeric(X["off"], errors="coerce")
        self.off_med_ = float(np.nanmedian(off_vals))

        self.cat_categories_: dict = {}
        Xp = self._build_features(X, fitting=True)

        # ---- Rater-factor refinement using by12_T ----
        # Requires y, rater_id (from raw X), and by12_T (from first Xp).
        by12_T  = Xp["by12_T"].values.astype(float)
        rater_ids = X["rater_id"].values          # aligned by index
        mask_ref = (
            np.isfinite(by12_T)
            & (by12_T > 1.0)
            & (y >= 10.0)
            & np.array([r is not None and not (isinstance(r, float) and np.isnan(r))
                        for r in rater_ids])
        )
        e_all  = np.where(mask_ref, np.log(y / np.where(by12_T > 0, by12_T, np.nan)), np.nan)
        e_med  = float(np.nanmedian(e_all[mask_ref]))
        e_adj  = e_all - e_med                    # centred residuals

        for rid, cur_factor in list(self.rater_corrector_.factors_.items()):
            vis_mask = mask_ref & (rater_ids == rid)
            if vis_mask.any():
                m_rid = float(np.median(e_adj[vis_mask]))
                self.rater_corrector_.factors_[rid] = cur_factor * float(np.exp(-m_rid))

        # Recalculate features with refined rater factors
        self.cat_categories_ = {}
        Xp = self._build_features(X, fitting=True)

        self.models_ = []
        for seed in range(5):
            m = HistGradientBoostingRegressor(
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                max_features=self.max_features,
                early_stopping=False,
                random_state=seed,
            )
            m.fit(Xp, y)
            self.models_.append(m)

        # ExtraTrees on same features, NaN replaced by -999
        Xp_et = Xp.fillna(-999)
        self.et_model_ = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=0.33,
            n_jobs=-1,
            random_state=0,
        )
        self.et_model_.fit(Xp_et, y)

        self.feature_names_in_ = np.array(Xp.columns.tolist())
        return self

    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_orig = X.copy()
        Xp     = self._build_features(X_orig, fitting=False)

        hgb_preds = np.mean([m.predict(Xp) for m in self.models_], axis=0)
        Xp_et     = Xp.fillna(-999)
        et_preds  = self.et_model_.predict(Xp_et)
        preds     = 0.6 * hgb_preds + 0.4 * et_preds

        # Patient-level smoothing using u from the preprocessed feature matrix
        preds = smooth_predictions(preds, X_orig, Xp["a_u"].values)

        return np.clip(preds, 0, 132)


# ---------------------------------------------------------------------------
# 3. Cross-validation
# ---------------------------------------------------------------------------

def run_cv(train: pd.DataFrame) -> None:
    X = train.drop(columns=["target"])
    y = train["target"].values
    groups = train["patient_id"].values

    gkf = GroupKFold(n_splits=5)
    fold_rmses = []
    oof_preds = np.full(len(y), np.nan)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        t0 = time.perf_counter()
        est = TrajectoryRegressor()
        est.fit(X.iloc[tr_idx], y[tr_idx])
        preds = est.predict(X.iloc[va_idx])
        oof_preds[va_idx] = preds
        rmse = np.sqrt(np.mean((y[va_idx] - preds) ** 2))
        fold_rmses.append(rmse)
        elapsed = time.perf_counter() - t0
        print(f"  Fold {fold_idx + 1}: RMSE = {rmse:.4f}  ({elapsed:.1f}s)")

    fold_rmses = np.array(fold_rmses)
    oof_rmse   = np.sqrt(np.mean((y - oof_preds) ** 2))
    oof_r2     = r2_score(y, oof_preds)
    baseline   = np.sqrt(np.mean((y - y.mean()) ** 2))

    print()
    print(f"RMSE CV        = {fold_rmses.mean():.4f} ± {fold_rmses.std():.4f}")
    print(f"RMSE global OOF= {oof_rmse:.4f}")
    print(f"R²  global OOF = {oof_r2:.4f}")
    print(f"RMSE baseline  = {baseline:.4f}  (constant = mean)")


# ---------------------------------------------------------------------------
# 4. Skore report (first fold only)
# ---------------------------------------------------------------------------

def run_skore_report(train: pd.DataFrame) -> None:
    try:
        import skore

        X = train.drop(columns=["target"])
        y = train["target"].values
        groups = train["patient_id"].values

        gkf = GroupKFold(n_splits=5)
        first_split = next(iter(gkf.split(X, y, groups)))
        tr_idx, va_idx = first_split

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        # Pass an unfitted estimator — skore trains it with X_train/y_train
        report = skore.EstimatorReport(
            TrajectoryRegressor(),
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_va,
            y_test=y_va,
        )

        skore_cfg_path = ROOT / ".skore"
        with open(skore_cfg_path) as f:
            skore_cfg = json.load(f)
        workspace = skore_cfg.get("workspace", "")

        skore.login(mode="hub")
        project = skore.Project(name="bobathon-esilv", mode="hub", workspace=workspace)
        project.put(RUN_NAME, report)
        print(f"skore: report '{RUN_NAME}' uploaded to hub workspace '{workspace}'")

    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"skore report failed (skipped): {exc}", stacklevel=2)


# ---------------------------------------------------------------------------
# 5. Submission
# ---------------------------------------------------------------------------

def run_submission(train: pd.DataFrame, X_test: pd.DataFrame,
                   sample_submission: pd.DataFrame) -> None:
    X_tr = train.drop(columns=["target"])
    y_tr = train["target"].values

    est = TrajectoryRegressor()
    est.fit(X_tr, y_tr)
    preds = est.predict(X_test)

    sub = pd.DataFrame({"Index": X_test["Index"].values, "target": preds})
    sub = sample_submission[["Index"]].merge(sub, on="Index", how="left")

    expected_idx = set(sample_submission["Index"])
    got_idx      = set(sub["Index"])
    assert expected_idx == got_idx, "Index mismatch between submission and sample_submission"
    assert np.all(np.isfinite(sub["target"].values)), "Non-finite predictions detected"
    assert sub["target"].between(0, 132).all(), "Predictions outside [0, 132]"

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    out_path = SUBMISSIONS_DIR / f"{RUN_NAME}.csv"
    sub.to_csv(out_path, index=False)

    print(f"\nSubmission: {len(sub):,} rows  →  {out_path.relative_to(ROOT)}")
    print(f"  mean={sub['target'].mean():.3f}  "
          f"min={sub['target'].min():.3f}  "
          f"max={sub['target'].max():.3f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Bobathon regression pipeline")
    parser.add_argument("--no-cv",    action="store_true", help="Skip cross-validation")
    parser.add_argument("--no-skore", action="store_true", help="Skip skore report upload")
    args = parser.parse_args()

    print("=" * 60)
    print(f"RUN: {RUN_NAME}")
    print("=" * 60)

    print("\n--- 1. Loading data ---")
    train, X_test, sample_submission = load_data()

    if not args.no_cv:
        print("\n--- 3. Cross-validation (GroupKFold, 5 folds) ---")
        run_cv(train)

    if not args.no_skore:
        print("\n--- 4. Skore report (fold 1) ---")
        run_skore_report(train)

    print("\n--- 5. Submission ---")
    run_submission(train, X_test, sample_submission)

    print("\nDone.")


if __name__ == "__main__":
    main()
