"""
Three classifiers (logistic, LDA, GB) evaluated via walk-forward CV. Beyond standard performance metrics, an asymmetric cost
framework is applied because missing an actual spike (FN) carries an opportunity cost while raising a false alarm (FP) carries a smaller direct
cost, resulting in a profit-optimal decision threshold tau*=r/(1+r) where r is FP:TP cost ratio.
___Outputs___
- prints results table: accuracy and E[profit] at tau=0.5 and tau*, per fold per model, along with their respective averages
- results/roc_curves.png: ROC curves for all three models (at fold 5), with important thresholds marked
- results/profit_vs_threshold.png : E[profit] as function of threshold for all three models (also at fold 5)
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from feature_engineering import build_feature_matrix
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, auc
from walk_forward_cv import walk_forward_splits

FEATURE_COLS = ["period_sin_1", "period_cos_1", "day_sin_1", "day_cos_1", "nswprice_lag1", "nswprice_lag48", "nswprice_lag336", "nswdemand_lag1", "nswdemand_lag48",
                "nswdemand_lag336", "nswdemand", "vicprice", "vicdemand", "transfer",]  # see regression.py
TARGET       = "class"
N_SPLITS     = 5
RESULTS_DIR  = "results"
# asymmetric cost parameters
COST_TP = 1.0  # profit from TP
COST_FP = 0.65  # cost of FP
# analytical optimal threshold follows tau* = cost_{FP} / (cost_{TP} + cost_{FP}), see paper
TAU_STAR = COST_FP / (COST_TP + COST_FP)
TAU_DEFAULT = 0.5  # (guessing)

def encode_target(features: pd.DataFrame) -> np.ndarray:
    # class column is binary (UP=1, DOWN=0)
    return (features[TARGET] == "UP").astype(int).values

def compute_profit(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    cost_tp: float = COST_TP,
    cost_fp: float = COST_FP,
) -> float:
    """
    expected profit per observation at given classification threshold, note that profit = (cost_tp*TP-cost_fp*FP)/N
    note also that FN and TN both carry zero cost because failing to act means missing a profit opportunity that's already captured by TP term, so incurs no direct loss
    """
    y_pred = (y_proba >= threshold).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    return (cost_tp*tp-cost_fp*fp)/len(y_true)

def compute_precision(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> float:
    # precision: TP/(TP+FP)
    y_pred = (y_proba >= threshold).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    return float(tp/(tp+fp))
def compute_recall(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> float:
    # recall: TP/(TP+FN)
    y_pred = (y_proba >= threshold).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return float(tp/(tp+fn))

def build_models() -> dict:
    # logistic regression and LDA wrapped with StandardScaler but GradientBoostingClassifier is tree-based so no scaler needed
    logit = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)),  # efficient solver of Hessian matrix
    ])
    lda = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearDiscriminantAnalysis()),
    ])
    gbc = GradientBoostingClassifier(
        n_estimators     = 300,
        learning_rate    = 0.05,
        max_depth        = 4,
        subsample        = 0.8,
        min_samples_leaf = 20,
        random_state     = 7,
    )
    return {"Logistic": logit, "LDA": lda, "GBC": gbc}

def run_classification_cv(
    features: pd.DataFrame,
    n_splits: int = N_SPLITS,
) -> dict:
    # runs walk-forward CV for the above classifiers. At each fold both the default threshold of 0.5 and the profit-optimal threshold are evaluated.
    X = features[FEATURE_COLS].values
    Y = encode_target(features)
    models = build_models()
    results = {
        name: {"folds": [], "last_model": None, "last_y_true": None, "last_y_proba": None}
        for name in models
    }
    fold_list = list(walk_forward_splits(len(features), n_splits))
    for fold_num, (train_index, test_index) in enumerate(fold_list, start=1):
        X_train, Y_train = X[train_index], Y[train_index]
        X_test, Y_test = X[test_index], Y[test_index]
        for name, model in models.items():
            model.fit(X_train, Y_train)
            y_proba = model.predict_proba(X_test)[:, 1]  # P(UP)
            prec_def = compute_precision(Y_test, y_proba, TAU_DEFAULT)
            prec_opt = compute_precision(Y_test, y_proba, TAU_STAR)
            rec_def = compute_recall(Y_test, y_proba, TAU_DEFAULT)
            rec_opt = compute_recall(Y_test, y_proba, TAU_STAR)
            prof_def = compute_profit(Y_test, y_proba, TAU_DEFAULT)
            prof_opt = compute_profit(Y_test, y_proba, TAU_STAR)
            results[name]["folds"].append({
                "precision_default" : prec_def,
                "precision_optimal" : prec_opt,
                "recall_default" : rec_def,
                "recall_optimal" : rec_opt,
                "profit_default" : prof_def,
                "profit_optimal" : prof_opt,
            })
            if fold_num == len(fold_list):
                results[name]["last_model"]   = model
                results[name]["last_y_true"]  = Y_test
                results[name]["last_y_proba"] = y_proba
            # disclosure that Gemini was used entirely for this block due to experiencing difficulties with formatting
            print(
                f"  Fold {fold_num} | {name:8s}   ->   "
                f"Precision @ 0.5={prec_def:.3f}   Precision @ τ*={prec_opt:.3f}   "
                f"Recall @ 0.5={rec_def:.3f}   Recall @ τ*={rec_opt:.3f}   "
                f"Profit @ 0.5={prof_def:.4f}   Profit @ τ*={prof_opt:.4f}"
            )
    return results

def build_results_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, data in results.items():
        for fold_num, fold in enumerate(data["folds"], start=1):
            rows.append({"Model": name, "Fold": fold_num, **fold})  # seemed more convenient to unpack with kwargs
    df = pd.DataFrame(rows)
    avg_rows = []
    for name, data in results.items():
        # averages
        avg_rows.append({
            "Model": name, "Fold": "Avg",
            "precision_default" : np.mean([f["precision_default"] for f in data["folds"]]),
            "precision_optimal" : np.mean([f["precision_optimal"] for f in data["folds"]]),
            "recall_default" : np.mean([f["recall_default"] for f in data["folds"]]),
            "recall_optimal" : np.mean([f["recall_optimal"] for f in data["folds"]]),
            "profit_default" : np.mean([f["profit_default"] for f in data["folds"]]),
            "profit_optimal" : np.mean([f["profit_optimal"] for f in data["folds"]]),
        })
    df = pd.concat([df, pd.DataFrame(avg_rows)], ignore_index=True)
    df = df.rename(columns={"precision_default" : "Precision @ 0.5", "precision_optimal" : f"Precision @ τ*({TAU_STAR:.2f})", "recall_default" : "Recall @ 0.5",
                            "recall_optimal" : f"Recall @ τ*({TAU_STAR:.2f})", "profit_default" : "Profit @ 0.5", "profit_optimal" : f"Profit @ τ*({TAU_STAR:.2f})",})
    return df.set_index(["Model", "Fold"])

def plot_roc_curves(results: dict) -> None:
    # ROC curves for three models using fold 5 predictions with two operating points marked on each curve
    colors = {"Logistic": "blue", "LDA": "red", "GBC": "green"}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random classifier")
    for name, clr in colors.items():
        y_true = results[name]["last_y_true"]
        y_proba = results[name]["last_y_proba"]
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        roc_auc =auc(fpr, tpr)
        ax.plot(fpr, tpr, color=clr, lw=1.5, label=f"{name} (AUC = {roc_auc:.3f})")
        for tau, marker, label in [
            (TAU_DEFAULT, "o", f"τ=0.5"),  # see free LaTeX repo at https://latexeditor.lagrida.com/
            (TAU_STAR, "^", f"τ*={TAU_STAR:.2f}"),
        ]:
            idx = np.argmin(np.abs(thresholds - tau))
            # extensive Gemini use for nice formatting (along with other potenitally unnoted parts of program)
            ax.scatter(fpr[idx], tpr[idx], color=clr, marker=marker, s=60, zorder=5)
    ax.scatter([], [], color="grey", marker="o", s=60, label="τ = 0.50")
    ax.scatter([], [], color="grey", marker="^", s=60, label=f"τ* = {TAU_STAR:.2f}")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC Curves (Fold 5 Validation)")
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=150)
    plt.close(fig)
    print("... Saved: results/roc_curves.png")

def plot_profit_vs_threshold(results: dict) -> None:
    colors = {"Logistic": "blue", "LDA": "red", "GBC": "green"}
    thresholds = np.linspace(0.01, 0.99, 200)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, clr in colors.items():
        y_true = results[name]["last_y_true"]
        y_proba = results[name]["last_y_proba"]
        profits = [compute_profit(y_true, y_proba, t) for t in thresholds]
        ax.plot(thresholds, profits, color=clr, lw=1.5, label=name)
    ax.axvline(TAU_DEFAULT, color="black", ls="--", lw=1.0, label="τ = 0.50")
    ax.axvline(TAU_STAR, color ="red", ls="--", lw=1.0, label=f"τ* = {TAU_STAR:.2f}")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("decision threshold (τ)")
    ax.set_ylabel("E[profit] per obs")
    ax.set_title("Profit vs. Threshold (Fold 5 Validation)")
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "profit_vs_threshold.png"), dpi=150)
    plt.close(fig)
    print("... Saved: results/profit_vs_threshold.png")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Profit-optimal threshold τ* = {COST_FP}/({COST_TP}+{COST_FP}) = {TAU_STAR:.4f}\n")
    print("Loading and engineering features...")
    df = pd.read_csv("elec_data.csv")
    features = build_feature_matrix(df)
    print(f"\nRunning walk-forward CV ({N_SPLITS} folds)...\n")
    results = run_classification_cv(features)
    print("\n===  Results Table  ===")
    table = build_results_table(results)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nGenerating figures...")
    plot_roc_curves(results)
    plot_profit_vs_threshold(results)
    print("\nAll complete.")