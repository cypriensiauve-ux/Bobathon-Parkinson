"""
lab_answers.py — Answers to DAY1/DAY2 workbook questions.

Imports bob_pipeline read-only (never modified).
No skore.login / project.put — local evaluation only.
All output is also written to lab_answers_output.txt at the repo root.
"""

import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup: let Python find bob_pipeline without modifying it
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd
import skore
import skrub
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

OUTPUT_PATH = ROOT / "lab_answers_output.txt"
_lines: list[str] = []


def _print(*args, **kwargs):
    """Print to stdout and buffer for the output file."""
    text = " ".join(str(a) for a in args)
    print(text, **kwargs)
    _lines.append(text)


def _section(title: str):
    sep = "=" * 60
    _print(f"\n{sep}")
    _print(f"=== {title} ===")
    _print(sep)


def _flush():
    OUTPUT_PATH.write_text("\n".join(_lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

NUMERIC_COLS = [
    "sexM", "age_at_diagnosis", "age", "ledd",
    "time_since_intake_on", "time_since_intake_off", "on", "off",
]


def load_visits():
    X_train = pd.read_csv(ROOT / "data" / "X_train.csv")
    y_train = pd.read_csv(ROOT / "data" / "y_train.csv")
    X_test  = pd.read_csv(ROOT / "data" / "X_test.csv")
    visits  = X_train.merge(y_train, on="Index", how="inner")
    return visits, X_test


def _rmse_per_fold(rep) -> list[float]:
    """Extract per-fold RMSE values from a CrossValidationReport."""
    return [float(r.metrics.rmse()) for r in rep.reports_]


# ---------------------------------------------------------------------------
# Q13 / Q14 — Ridge and alpha
# ---------------------------------------------------------------------------

def q13_q14(visits, cv_splits):
    _section("Q13 / Q14 — Ridge, effect of alpha")

    X = visits[NUMERIC_COLS]
    y = visits["target"].values

    alphas = [0.01, 0.1, 1, 10, 100, 1000, 10000]
    all_fold_rmses = {}

    _print("\nEvaluating Ridge for each alpha with skore.evaluate …")
    for a in alphas:
        pipe = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=a))
        rep  = skore.evaluate(pipe, X, y, splitter=cv_splits)
        fold_rmses = _rmse_per_fold(rep)
        all_fold_rmses[a] = fold_rmses

    _print("\n  alpha       | pli1    | pli2    | pli3    | pli4    | pli5    | RMSE moyen | écart-type")
    _print("  " + "-" * 90)
    rmse_means, rmse_stds = [], []
    for a, folds in all_fold_rmses.items():
        m = np.mean(folds)
        s = np.std(folds)
        rmse_means.append(m)
        rmse_stds.append(s)
        fold_str = "  ".join(f"{v:.4f}" for v in folds)
        _print(f"  {a:10.2f}  | {fold_str}  |  {m:.4f}   |  {s:.4f}")

    rmse_range = max(rmse_means) - min(rmse_means)
    _print(f"\n  Écart max–min des RMSE moyens : {rmse_range:.4f}")

    best_idx   = int(np.argmin(rmse_means))
    best_alpha = alphas[best_idx]
    _print(f"\n  Meilleur alpha (RMSE moyen minimal) : {best_alpha}")

    # Coefficients: smallest vs largest alpha, fitted on full train
    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(X)

    ridge_small = Ridge(alpha=alphas[0]).fit(X_imp, y)
    ridge_large = Ridge(alpha=alphas[-1]).fit(X_imp, y)

    _print(f"\n  Coefficients Ridge — alpha_petit={alphas[0]}  vs  alpha_grand={alphas[-1]}")
    _print(f"  {'Feature':<30} {'coef_petit':>12} {'coef_grand':>12} {'variation_%':>12}")
    _print("  " + "-" * 70)
    for feat, cs, cl in zip(NUMERIC_COLS, ridge_small.coef_, ridge_large.coef_):
        if abs(cs) > 1e-12:
            var_pct = (cl - cs) / abs(cs) * 100
        else:
            var_pct = float("nan")
        _print(f"  {feat:<30} {cs:>12.4f} {cl:>12.4f} {var_pct:>11.1f}%")


# ---------------------------------------------------------------------------
# Q19 — Permutation importance: HGBR vs Ridge
# ---------------------------------------------------------------------------

def q19(visits, cv_splits):
    _section("Q19 — Importance des variables (HistGradientBoosting vs Ridge)")

    X = visits[NUMERIC_COLS]
    y = visits["target"].values

    train_idx, test_idx = cv_splits[0]
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y[train_idx],      y[test_idx]

    # HGBR — NaN conservés
    hgbr = HistGradientBoostingRegressor(random_state=0)
    hgbr.fit(X_tr, y_tr)

    _print("\nCalcul de la permutation importance HGBR sur le pli 1 …")
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(
        hgbr, X_te, y_te,
        n_repeats=10,
        random_state=0,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    # scoring=neg_root_mean_squared_error:
    # importances_mean > 0  means permuting INCREASES the score (neg_rmse goes up toward 0)
    # → the variable HURTS when permuted → it is important → importances_mean is POSITIVE
    # We want: hausse de RMSE = −importances_mean  (RMSE worsens when variable is permuted)
    # BUT: permutation_importance negates internally so that:
    #   importances_mean > 0 ↔️ variable is important (loss in neg_rmse = gain in RMSE)
    # So: hausse_rmse = pi.importances_mean  (already positive for important variables)
    imp_mean = pi.importances_mean    # positive = variable important (hausse de RMSE)
    imp_std  = pi.importances_std

    order = np.argsort(imp_mean)[::-1]
    _print("\n  Classement HGBR (hausse de RMSE lors de la permutation) :")
    _print(f"  {'Rang':<5} {'Feature':<30} {'Δ RMSE moy':>12} {'±':>4} {'écart-type':>12}")
    _print("  " + "-" * 68)
    for rank, i in enumerate(order, 1):
        _print(f"  {rank:<5} {NUMERIC_COLS[i]:<30} {imp_mean[i]:>12.4f}      {imp_std[i]:>12.4f}")

    # Ridge coefficients as proxy: |coef × std(feature)|
    _print("\n  Classement Ridge(alpha=1) par |coef × std(variable)| :")
    imp_ridge = SimpleImputer(strategy="median")
    X_tr_imp  = imp_ridge.fit_transform(X_tr)
    feat_std  = X_tr_imp.std(axis=0)
    ridge = Ridge(alpha=1).fit(X_tr_imp, y_tr)
    ridge_imp = np.abs(ridge.coef_ * feat_std)
    order_r   = np.argsort(ridge_imp)[::-1]
    _print(f"  {'Rang':<5} {'Feature':<30} {'|coef×std|':>12}")
    _print("  " + "-" * 50)
    for rank, i in enumerate(order_r, 1):
        _print(f"  {rank:<5} {NUMERIC_COLS[i]:<30} {ridge_imp[i]:>12.4f}")


# ---------------------------------------------------------------------------
# Q22 / Q23 — tabular_pipeline vs DataOps
# ---------------------------------------------------------------------------

def q22_q23(visits, cv_splits):
    _section("Q22 / Q23 — skrub tabular_pipeline vs DataOps")

    y = visits["target"].values
    X_full = visits.drop(columns=["Index", "patient_id", "target"])

    # (a) tabular_pipeline
    _print("\n(a) skrub.tabular_pipeline('regressor') …")
    model_tp = skrub.tabular_pipeline("regressor")
    rep_tp   = skore.evaluate(model_tp, X_full, y, splitter=cv_splits)
    fold_rmses_tp = _rmse_per_fold(rep_tp)
    _print(f"    RMSE par pli : {[round(v, 4) for v in fold_rmses_tp]}")
    _print(f"    RMSE moyen   : {np.mean(fold_rmses_tp):.4f}  ±  {np.std(fold_rmses_tp):.4f}")

    # (b) DataOps — exactement comme docs/DAY2.md section 6
    _print("\n(b) DataOps (skrub.var + mark_as_X avec GroupKFold) …")
    data  = skrub.var("visits", visits)
    X_op  = data.drop("target", axis=1).skb.mark_as_X(
        cv=GroupKFold(n_splits=5),
        split_kwargs={"groups": data["patient_id"]},
    )
    y_op  = data["target"].skb.mark_as_y()
    pred  = (
        X_op
        .skb.apply(skrub.TableVectorizer())
        .skb.apply(HistGradientBoostingRegressor(random_state=0), y=y_op)
    )
    # Pass data= with the named variable binding
    rep_do   = skore.evaluate(pred, data={"visits": visits})
    fold_rmses_do = _rmse_per_fold(rep_do)
    _print(f"    RMSE par pli : {[round(v, 4) for v in fold_rmses_do]}")
    _print(f"    RMSE moyen   : {np.mean(fold_rmses_do):.4f}  ±  {np.std(fold_rmses_do):.4f}")

    # Colonnes de X_op (avant mark_as_X, i.e. data.drop("target"))
    x_op_val  = data.drop("target", axis=1).skb.eval({"visits": visits})
    x_op_cols = list(x_op_val.columns)
    _print(f"\n  Colonnes de X_op ({len(x_op_cols)}) :")
    for col in x_op_cols:
        _print(f"    {col}")

    # Pli 1 : importance par permutation manuelle
    _print("\n  Importance par permutation manuelle sur le pli 1 …")
    _print("  (boucle sur les colonnes, 5 répétitions, random_state=0)")

    train_idx, test_idx = cv_splits[0]
    visits_tr = visits.iloc[train_idx].copy()
    visits_te = visits.iloc[test_idx].copy()
    y_te_fold = visits_te["target"].values

    # Fit the DataOps learner on the fold-1 TRAIN (which must include "target"
    # because the graph calls data.drop("target") and data["target"] internally)
    learner = pred.skb.make_learner()
    learner.fit({"visits": visits_tr})

    # Baseline predictions on the unshuffled test set
    baseline_preds = learner.predict({"visits": visits_te})
    baseline_rmse  = float(np.sqrt(np.mean((y_te_fold - baseline_preds) ** 2)))
    _print(f"\n  RMSE baseline (pli 1, non mélangé) : {baseline_rmse:.4f}")

    # Columns to permute: everything in visits_te except "target"
    perm_cols = [c for c in visits_te.columns if c != "target"]
    rng = np.random.default_rng(0)

    imp_results = {}
    for col in perm_cols:
        deltas = []
        for _ in range(5):
            te_copy = visits_te.copy()
            shuffled = te_copy[col].values.copy()
            rng.shuffle(shuffled)
            te_copy[col] = shuffled
            preds_shuf = learner.predict({"visits": te_copy})
            rmse_shuf  = float(np.sqrt(np.mean((y_te_fold - preds_shuf) ** 2)))
            deltas.append(rmse_shuf - baseline_rmse)
        imp_results[col] = (float(np.mean(deltas)), float(np.std(deltas)))

    sorted_cols = sorted(imp_results.items(), key=lambda kv: kv[1][0], reverse=True)
    _print(f"\n  {'Rang':<5} {'Feature':<35} {'Δ RMSE moy':>12} {'±':>4} {'écart-type':>12}")
    _print("  " + "-" * 72)
    for rank, (col, (m, s)) in enumerate(sorted_cols, 1):
        _print(f"  {rank:<5} {col:<35} {m:>12.4f}      {s:>12.4f}")

    _print("\n  Focus Index et patient_id :")
    for col_name in ["Index", "patient_id"]:
        if col_name in imp_results:
            m, s = imp_results[col_name]
            _print(f"    {col_name:<20}  Δ RMSE moy = {m:.4f}  ± {s:.4f}")


# ---------------------------------------------------------------------------
# Q25 — Erreurs du modèle final
# ---------------------------------------------------------------------------

def q25(visits, cv_splits):
    _section("Q25 — Erreurs du modèle final (TrajectoryRegressor)")

    import bob_pipeline  # imported, never modified

    train_full, X_test, _ = bob_pipeline.load_data()
    X_bp  = train_full.drop(columns=["target"])
    y_bp  = train_full["target"].values
    groups_bp = train_full["patient_id"].values
    cv_bp = list(GroupKFold(n_splits=5).split(X_bp, y_bp, groups=groups_bp))

    train_idx, test_idx = cv_bp[0]
    X_tr = X_bp.iloc[train_idx]
    y_tr = y_bp[train_idx]
    X_te = X_bp.iloc[test_idx]
    y_te = y_bp[test_idx]

    _print("\nAjustement de TrajectoryRegressor sur le pli 1 …")
    est = bob_pipeline.TrajectoryRegressor()
    est.fit(X_tr, y_tr)
    preds_te = est.predict(X_te)

    rmse_fold = float(np.sqrt(np.mean((y_te - preds_te) ** 2)))
    n_features = len(est.feature_names_in_)
    _print(f"\n  RMSE pli 1          : {rmse_fold:.4f}")
    _print(f"  Nombre de features  : {n_features}")

    # Erreur absolue par visite
    abs_err  = np.abs(y_te - preds_te)
    signed_err = preds_te - y_te   # positif = surestimation

    thr01 = np.percentile(abs_err, 99)
    thr05 = np.percentile(abs_err, 95)
    mask01 = abs_err >= thr01
    mask05 = abs_err >= thr05

    test_df = train_full.iloc[test_idx].copy()
    test_df["abs_err"]    = abs_err
    test_df["signed_err"] = signed_err
    test_df["preds"]      = preds_te

    # Visites par patient (sur tout le train)
    visit_counts = train_full.groupby("patient_id").size()
    test_df["n_visits_patient"] = test_df["patient_id"].map(visit_counts)

    # Première / dernière visite d'un patient dans le TRAIN complet
    first_visit_idx = train_full.groupby("patient_id")["age"].idxmin()
    last_visit_idx  = train_full.groupby("patient_id")["age"].idxmax()
    test_df["is_first"] = test_df.index.isin(first_visit_idx.values)
    test_df["is_last"]  = test_df.index.isin(last_visit_idx.values)

    # Années depuis le diagnostic
    test_df["ysd"] = test_df["age"] - test_df["age_at_diagnosis"]

    subsets = {
        "pires 1 %":  test_df[mask01],
        "pires 5 %":  test_df[mask05],
        "toutes":     test_df,
    }

    def pct_miss(df, col):
        return f"{df[col].isna().mean() * 100:.1f}%"

    def med(df, col):
        v = pd.to_numeric(df[col], errors="coerce")
        return f"{v.median():.2f}"

    def pct_cohort_b(df):
        return f"{(df['cohort'] == 'B').mean() * 100:.1f}%"

    _print("\n  Tableau comparatif des pires visites\n")
    rows = [
        ("% off manquant",              lambda df: pct_miss(df, "off")),
        ("% on manquant",               lambda df: pct_miss(df, "on")),
        ("% ledd manquant",             lambda df: pct_miss(df, "ledd")),
        ("% time_since_intake_on miss", lambda df: pct_miss(df, "time_since_intake_on")),
        ("% time_since_intake_off miss",lambda df: pct_miss(df, "time_since_intake_off")),
        ("médiane time_since_intake_on", lambda df: med(df, "time_since_intake_on")),
        ("médiane time_since_intake_off",lambda df: med(df, "time_since_intake_off")),
        ("% cohorte B",                 lambda df: pct_cohort_b(df)),
        ("médiane ysd (ans depuis diag)",lambda df: med(df, "ysd")),
        ("% age_at_diagnosis manquant", lambda df: pct_miss(df, "age_at_diagnosis")),
        ("nb visites médian du patient",lambda df: f"{df['n_visits_patient'].median():.0f}"),
        ("% 1re visite du patient",     lambda df: f"{df['is_first'].mean() * 100:.1f}%"),
        ("% dernière visite du patient",lambda df: f"{df['is_last'].mean() * 100:.1f}%"),
        ("médiane target",              lambda df: med(df, "target")),
        ("quantile 10% target",         lambda df: f"{pd.to_numeric(df['target'], errors='coerce').quantile(0.10):.2f}"),
        ("quantile 90% target",         lambda df: f"{pd.to_numeric(df['target'], errors='coerce').quantile(0.90):.2f}"),
        ("erreur signée moyenne",       lambda df: f"{df['signed_err'].mean():.4f}"),
    ]

    col_w = 34
    header = f"  {'Métrique':<{col_w}} {'pires 1 %':>12}  {'pires 5 %':>12}  {'toutes':>12}"
    sep_line = "  " + "-" * (col_w + 42)
    _print(header)
    _print(sep_line)
    for label, fn in rows:
        vals = [fn(subsets[k]) for k in ("pires 1 %", "pires 5 %", "toutes")]
        _print(f"  {label:<{col_w}} {vals[0]:>12}  {vals[1]:>12}  {vals[2]:>12}")

    # Répartition gene
    _print("\n  Répartition de 'gene' (dont manquant) :")
    for sname, sdf in subsets.items():
        _print(f"\n    [{sname}]")
        gc = sdf["gene"].fillna("(manquant)").value_counts(normalize=True) * 100
        for g, pct in gc.items():
            _print(f"      {g:<20}  {pct:.1f}%")

    # Top-5 rater_id parmi les pires 1 %
    _print("\n  Top-5 rater_id parmi les pires 1 % :")
    worst1   = subsets["pires 1 %"]
    all_te   = subsets["toutes"]
    rc       = worst1["rater_id"].value_counts().head(5)
    total_all = len(all_te)
    _print(f"  {'rater_id':<20} {'n (pires 1%)':>14} {'part (toutes)':>15}")
    _print("  " + "-" * 52)
    for rid, cnt in rc.items():
        cnt_all = (all_te["rater_id"] == rid).sum()
        _print(f"  {str(rid):<20} {cnt:>14}  {cnt_all / total_all * 100:>13.1f}%")

    _print(f"\n  Taille pli test : {len(test_df):,} visites")
    _print(f"  Pires 1 % : {mask01.sum():,} visites  (seuil absErr ≥ {thr01:.2f})")
    _print(f"  Pires 5 % : {mask05.sum():,} visites  (seuil absErr ≥ {thr05:.2f})")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()

    _print("Chargement des données …")
    visits, X_test = load_visits()

    X  = visits[NUMERIC_COLS]
    y  = visits["target"].values
    cv_splits = list(
        GroupKFold(n_splits=5).split(X, y, groups=visits["patient_id"])
    )
    _print(f"  {len(visits):,} visites d'entraînement, {len(cv_splits)} plis GroupKFold")

    q13_q14(visits, cv_splits)
    q19(visits, cv_splits)
    q22_q23(visits, cv_splits)
    q25(visits, cv_splits)

    elapsed = time.perf_counter() - t_start
    _print(f"\n{'=' * 60}")
    _print(f"Durée totale : {elapsed / 60:.1f} min ({elapsed:.0f}s)")

    _flush()
    _print(f"\nRésultats écrits dans : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()