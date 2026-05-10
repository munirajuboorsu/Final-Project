"""
evaluate.py
-----------
Evaluation utilities:
  - compute_metrics()   : AUROC, AUPRC, Brier, F1, TPR/FPR/FNR
  - fairness_audit()    : per-age-group breakdown
  - All matplotlib figures used in the report
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    f1_score, brier_score_loss, confusion_matrix,
)

# Consistent colour palette across all figures
PALETTE = {
    "XGBoost":        "#E63946",
    "Transformer":    "#6A4C93",
    "CNN (semantic)": "#2A9D8F",
    "ResNet":         "#E9C46A",
    "CNN (random)":   "#F4A261",
}

# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray,
                    threshold: float = 0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "AUROC": roc_auc_score(y_true, y_proba),
        "AUPRC": average_precision_score(y_true, y_proba),
        "Brier": brier_score_loss(y_true, y_proba),
        "F1":    f1_score(y_true, y_pred, zero_division=0),
        "TPR":   tpr, "FPR": fpr, "FNR": fnr,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


# ---------------------------------------------------------------------------
# Fairness audit
# ---------------------------------------------------------------------------

def fairness_audit(y_true: np.ndarray, y_proba: np.ndarray,
                   ages: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """AUROC and FNR broken down by age group."""
    bins   = [0, 35, 60, 200]
    labels = ["Young (<35)", "Middle (35–60)", "Senior (60+)"]
    groups = pd.cut(ages, bins=bins, labels=labels, right=False)
    rows   = []
    for grp in labels:
        mask = (groups == grp).values
        if mask.sum() == 0:
            continue
        yt, yp = y_true[mask], y_proba[mask]
        if yt.sum() < 5:
            continue
        m = compute_metrics(yt, yp, threshold)
        rows.append({
            "Age Group": grp,
            "N":         int(mask.sum()),
            "Pos Rate":  round(float(yt.mean()), 4),
            "AUROC":     round(m["AUROC"], 4),
            "FNR":       round(m["FNR"],   4),
            "FPR":       round(m["FPR"],   4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure 1 – ROC curves
# ---------------------------------------------------------------------------

def plot_roc_curves(results: dict, save_path: str = None):
    """results = {model_name: (y_true, y_proba)}"""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (yt, yp) in results.items():
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        ax.plot(fpr, tpr, label=f"{name}  (AUC = {auc:.4f})",
                color=PALETTE.get(name), lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curves — Test Set", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 2 – Precision-Recall curves
# ---------------------------------------------------------------------------

def plot_pr_curves(results: dict, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (yt, yp) in results.items():
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = average_precision_score(yt, yp)
        ax.plot(rec, prec, label=f"{name}  (AP = {ap:.4f})",
                color=PALETTE.get(name), lw=2)
    baseline = np.mean(list(results.values())[0][0])
    ax.axhline(baseline, color="k", linestyle="--", lw=1,
               label=f"No-skill baseline (pos = {baseline:.3f})")
    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision–Recall Curves — Test Set", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 3 – Training curves (val AUROC vs epoch)
# ---------------------------------------------------------------------------

def plot_training_curves(histories: dict, save_path: str = None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, hist in histories.items():
        epochs = range(1, len(hist["val_auroc"]) + 1)
        ax.plot(epochs, hist["val_auroc"], label=name,
                color=PALETTE.get(name), lw=2)
    ax.set_xlabel("Epoch",             fontsize=12)
    ax.set_ylabel("Validation AUROC",  fontsize=12)
    ax.set_title("Validation AUROC during Training", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 4 – Ablation bar chart
# ---------------------------------------------------------------------------

def plot_ablation_bar(ablation_results: dict, title: str,
                      ylabel: str = "AUROC", save_path: str = None):
    names  = list(ablation_results.keys())
    values = list(ablation_results.values())
    colors = [PALETTE.get(n, "#888888") for n in names]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=colors, width=0.45,
                  edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0005,
                f"{val:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    lo = min(values) - 0.005
    hi = max(values) + 0.008
    ax.set_ylim(lo, hi)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title,   fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 5 – Fairness audit grouped bar
# ---------------------------------------------------------------------------

def plot_fairness(fairness_df: pd.DataFrame, model_name: str = "Best Model",
                  save_path: str = None):
    groups = fairness_df["Age Group"].tolist()
    aurocs = fairness_df["AUROC"].astype(float).tolist()
    fnrs   = fairness_df["FNR"].astype(float).tolist()
    x      = np.arange(len(groups))
    w      = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - w/2, aurocs, w, label="AUROC", color="#2A9D8F", edgecolor="white")
    b2 = ax.bar(x + w/2, fnrs,   w, label="FNR",   color="#E63946", edgecolor="white")
    for bar, val in zip(b1, aurocs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(b2, fnrs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Fairness Audit by Age Group — {model_name}",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 6 – Confusion matrix heat-map
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_proba, model_name: str,
                           threshold: float = 0.5, save_path: str = None):
    y_pred = (y_proba >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im  = ax.imshow(cm, cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No Default", "Default"], fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No Default", "Default"], fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 7 – Score distributions
# ---------------------------------------------------------------------------

def plot_score_distributions(y_true, y_proba, model_name: str, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_proba[y_true == 0], bins=60, alpha=0.6,
            color="#457B9D", label="No Default (0)", density=True)
    ax.hist(y_proba[y_true == 1], bins=60, alpha=0.6,
            color="#E63946", label="Default (1)",    density=True)
    ax.set_xlabel("Predicted Probability", fontsize=12)
    ax.set_ylabel("Density",               fontsize=12)
    ax.set_title(f"Predicted Score Distributions — {model_name}",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 8 – Feature importance (XGBoost)
# ---------------------------------------------------------------------------

def plot_feature_importance(importances: dict, save_path: str = None):
    names  = list(importances.keys())
    values = list(importances.values())
    order  = np.argsort(values)
    names  = [names[i]  for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names, values, color="#E63946", edgecolor="white")
    ax.set_xlabel("F-score (XGBoost)", fontsize=12)
    ax.set_title("XGBoost Feature Importances", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
