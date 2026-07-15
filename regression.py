"""
This is the regression model over three competing models (Ridge, Lasso, Gradient Boosting), evaluated via walk-forward expanding-window CV. For each fold the models are
fit on the training slice and scored on the held-out test slice.
___Outputs___
- print results table: MAE and RMSE per fold per model, plus averages.
- results/actual_vs_predicted.png : time-series overlay for fold 5.
- results/feature_importance.png  : gradient boosting feature importances
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from feature_engineering import build_feature_matrix
from walk_forward_cv import walk_forward_splits

FEATURE_COLS = [
    # Fourier cyclical time encodings
    "period_sin_1", "period_cos_1", "day_sin_1",    "day_cos_1",
    # AR price lags
    "nswprice_lag1", "nswprice_lag48", "nswprice_lag336",
    # load lags
    "nswdemand_lag1", "nswdemand_lag48", "nswdemand_lag336",
    # other market variables
    "nswdemand", "vicprice", "vicdemand", "transfer",
]
TARGET      = "nswprice"
N_SPLITS    = 5
RESULTS_DIR = "results"

# performance metrics
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

# the actual models are built in function so that they can be instantiated anew for each fold (prevents data leakage)
def build_models() -> dict:
    """
    Returns a dictionary of aforementioned sklearn estimators. Ridge and Lasso wrapped in a Pipeline with StandardScaler because L1 and L2 regularisation penalises
    coefficient magnitudes. GradientBoostingRegressor is tree-based (scale-invariant) so no scaler needed but Pipeline wrapper keeps the interface uniform because no
    harm done. RidgeCV/LassoCV select regularisation parameter automatically via internal cross-validation
    """
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  RidgeCV(alphas=np.logspace(-2, 3, 50))),  # tests 50 alphas from 0.01 to 1000
    ])
    lasso = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LassoCV(alphas=np.logspace(-4, 1, 50),
                           max_iter=10_000,
                           cv=3)),
    ])
    gbm = GradientBoostingRegressor(
        n_estimators     = 300,
        learning_rate    = 0.05,
        max_depth        = 4,
        subsample        = 0.8,
        min_samples_leaf = 20,
        random_state     = 7,
    )
    return {"Ridge": ridge, "Lasso": lasso, "GBM": gbm}

def run_regression_cv(
    features: pd.DataFrame,
    n_splits: int = N_SPLITS,
) -> dict:
    """
    Runs the CV on each model.
    results : {model_name: {"folds": [{mae, rmse}], "last_model": fitted_estimator}}
    """
    X = features[FEATURE_COLS].values
    y = features[TARGET].values
    models    = build_models()
    results   = {name: {"folds": [], "last_model": None} for name in models}
    fold_list = list(walk_forward_splits(len(features), n_splits))
    for fold_num, (train_index, test_index) in enumerate(fold_list, start=1):
        X_train, y_train = X[train_index], y[train_index]
        X_test,  y_test  = X[test_index],  y[test_index]
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            fold_mae  = mae(y_test, y_pred)
            fold_rmse = rmse(y_test, y_pred)
            results[name]["folds"].append({"mae": fold_mae, "rmse": fold_rmse})
            # last fold's fitted model used for figures
            if fold_num == len(fold_list):
                results[name]["last_model"] = model
            print(f"  Fold {fold_num} | {name:5s} -> MAE={fold_mae:.4f}  RMSE={fold_rmse:.4f}")
    return results

def build_results_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, data in results.items():
        for fold_num, fold in enumerate(data["folds"], start=1):
            rows.append({"Model": name, "Fold": fold_num,
                         "MAE": fold["mae"], "RMSE": fold["rmse"]})
    df = pd.DataFrame(rows)
    # appending average row per model might just be interesting to see but not really necessary
    avg_rows = []
    for name, data in results.items():
        avg_mae  = np.mean([f["mae"]  for f in data["folds"]])
        avg_rmse = np.mean([f["rmse"] for f in data["folds"]])
        avg_rows.append({"Model": name, "Fold": "Avg",
                         "MAE": avg_mae, "RMSE": avg_rmse})
    df = pd.concat([df, pd.DataFrame(avg_rows)], ignore_index=True)
    return df.set_index(["Model", "Fold"])

def plot_actual_vs_predicted(
    features: pd.DataFrame,
    results: dict,
    n_splits: int = N_SPLITS,
    window: int = 48 * 4,  # 4 days of half-hourly obs
) -> None:
    """
    Plots actual vs. predicted nswprice for last fold's test slice. The 4-day window is positioned at the highest-variance segment of the fold 5 validation set (which
    is identified by rolling variance scan) so that plot captures a representative price spike/period where model differences most visible (see figure caption)
    """
    fold_list = list(walk_forward_splits(len(features), n_splits))
    _, train_index = fold_list[-1]
    y_train_full = features[TARGET].values[train_index]
    # locates 4-day window with maximum price variance (most spike-active) ("zoom in" for readability of figure)
    variances  = [np.var(y_train_full[i:i+window]) for i in range(len(y_train_full) - window)]
    best_start = int(np.argmax(variances))
    y_val = y_train_full[best_start : best_start + window]
    t     = np.arange(window)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, y_val, label="Actual", color="grey", lw=1.5, zorder=3)
    colors = {"Ridge": "red", "Lasso": "blue", "GBM": "green"}
    for name, clr in colors.items():
        model  = results[name]["last_model"]
        y_pred = model.predict(features[FEATURE_COLS].values[train_index])
        ax.plot(t, y_pred[best_start : best_start + window],
                label=name, color= clr, lw=1.0, alpha=0.85)
    ax.set_xlabel("half-hour intervals (4-day spike window, fold 5)")
    ax.set_ylabel("NSW price (normalized)")
    ax.set_title("Actual vs. Predicted NSW Electricity Price, Fold 5 (peak volatility window)")
    ax.legend(framealpha=0.9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "actual_vs_predicted_nsw_elec_prices.png"), dpi=150)
    plt.close(fig)
    print("... Saved: results/actual_vs_predicted_nsw_elec_prices.png")

def plot_feature_importance(results: dict) -> None:
    """
    Horizontal bar chart of gradient boosting feature importances specifically from fold 5.
    """
    gbm_model = results["GBM"]["last_model"]
    importances = gbm_model.feature_importances_
    index = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.barh(
        [FEATURE_COLS[i] for i in index],
        importances[index],
        color="#0F0D94",  # fun custom color
        edgecolor="white",
        height=0.7,
    )
    ax.set_xlabel("feature importance (impurity-based)")  # standard for GB
    ax.set_title("GB Feature Importances on Fold 5")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "feature_importance_hist.png"), dpi=150)
    plt.close(fig)
    print("... Saved: results/feature_importance_hist.png")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Loading and engineering features...")
    df = pd.read_csv("elec_data.csv")
    features = build_feature_matrix(df)
    print(f"\nRunning walk-forward CV ({N_SPLITS} folds)...\n")
    results = run_regression_cv(features)
    print("\n===  Results Table  ===")
    table = build_results_table(results)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nGenerating figures...")
    plot_actual_vs_predicted(features, results)
    plot_feature_importance(results)
    print("\nAll done.")