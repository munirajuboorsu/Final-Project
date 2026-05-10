"""
run_experiments.py
------------------
Master script. Runs everything in sequence:

  Step 1  – Preprocess data (split + fit preprocessors)
  Step 2  – Train XGBoost baseline
  Step 3  – Train Transformer, CNN1D, ResNet1D  (best imbalance strategy
             chosen on validation AUROC)
  Step 4  – Ablation 1: semantic vs random feature ordering (CNN)
  Step 5  – Ablation 2: CNN vs ResNet  (skip-connection effect)
  Step 6  – Fairness audit by age group
  Step 7  – Save all figures and JSON results

Usage:
    python src/run_experiments.py  --data data/cs-training.csv

All artefacts are written to:
    models/   – saved weights (.pt) and preprocessors (.pkl)
    results/  – metrics_summary.json, ablation*.json, fairness*.csv
    figures/  – all .png plots
"""

import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from preprocess  import load_and_split, Preprocessor, get_xy, SEMANTIC_ORDER, RANDOM_ORDER
from models      import get_model
from train       import train_model, predict_proba
from evaluate    import (
    compute_metrics, fairness_audit,
    plot_roc_curves, plot_pr_curves, plot_training_curves,
    plot_ablation_bar, plot_fairness,
    plot_confusion_matrix, plot_score_distributions,
    plot_feature_importance,
)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
for d in [MODELS_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helpers
# ============================================================

def _best_strategy(model_name, model_fn, X_tr, y_tr, X_val, y_val):
    """Train the model with each imbalance strategy; return best (strategy, history, model)."""
    best_auroc    = -1.0
    best_strategy = None
    best_hist     = None
    best_model    = None

    for strategy in ["weighted", "smote", "none"]:
        print(f"    [{model_name}] strategy={strategy}")
        m    = model_fn()
        hist = train_model(
            m, X_tr, y_tr, X_val, y_val,
            imbalance_strategy=strategy,
            lr=1e-3, batch_size=1024, max_epochs=100, patience=10,
            device=DEVICE, verbose=True,
        )
        if hist["best_val_auroc"] > best_auroc:
            best_auroc    = hist["best_val_auroc"]
            best_strategy = strategy
            best_hist     = hist
            best_model    = m

    print(f"    [{model_name}] best strategy = {best_strategy}  "
          f"val_AUROC = {best_auroc:.4f}")
    return best_strategy, best_hist, best_model


# ============================================================
# Step 2 – XGBoost baseline
# ============================================================

def run_xgboost(X_tr, y_tr, X_val, y_val, X_te, y_te):
    import xgboost as xgb
    print("\n── XGBoost baseline ─────────────────────────────────────────────")
    scale = int((y_tr == 0).sum() / (y_tr == 1).sum())
    clf   = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale, use_label_encoder=False,
        eval_metric="auc", random_state=42, n_jobs=-1,
        early_stopping_rounds=20,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    proba_val  = clf.predict_proba(X_val)[:, 1]
    proba_test = clf.predict_proba(X_te)[:, 1]
    val_m  = compute_metrics(y_val, proba_val)
    test_m = compute_metrics(y_te,  proba_test)
    print(f"  val_AUROC={val_m['AUROC']:.4f}  test_AUROC={test_m['AUROC']:.4f}")

    # Feature importance
    fi = clf.get_booster().get_fscore()
    plot_feature_importance(fi, save_path=str(FIGURES_DIR / "fig_xgb_importance.png"))

    return clf, proba_test, test_m


# ============================================================
# Step 3 – Neural models
# ============================================================

def run_neural_models(X_tr, y_tr, X_val, y_val, X_te, y_te):
    print("\n── Neural models ────────────────────────────────────────────────")
    neural_results = {}   # name -> test metrics
    neural_probas  = {}   # name -> test proba
    histories      = {}

    configs = {
        "Transformer": lambda: get_model("transformer", input_dim=10,
                                          d_model=32, n_heads=4, n_layers=2,
                                          d_ff=128, dropout=0.1),
        "CNN (semantic)": lambda: get_model("cnn", input_dim=10,
                                             n_filters=64, dropout=0.3),
        "ResNet":          lambda: get_model("resnet", input_dim=10,
                                              n_filters=64, dropout=0.3),
    }

    for name, model_fn in configs.items():
        print(f"\n  Training {name} …")
        strategy, hist, model = _best_strategy(
            name, model_fn, X_tr, y_tr, X_val, y_val
        )
        torch.save(model.state_dict(),
                   str(MODELS_DIR / f"{name.replace(' ', '_').lower()}.pt"))

        proba_test = predict_proba(model, X_te, device=DEVICE)
        test_m     = compute_metrics(y_te, proba_test)
        print(f"  {name} test_AUROC = {test_m['AUROC']:.4f}")

        neural_results[name] = {**test_m, "best_strategy": strategy}
        neural_probas[name]  = proba_test
        histories[name]      = hist

    return neural_results, neural_probas, histories


# ============================================================
# Step 4 – Ablation 1: semantic vs random ordering
# ============================================================

def run_ablation_ordering(train_df, val_df, test_df):
    print("\n── Ablation 1: semantic vs random feature ordering ──────────────")
    ablation = {}
    for order_name in ["semantic", "random"]:
        prep = Preprocessor.load(str(MODELS_DIR / f"preprocessor_{order_name}.pkl"))
        X_tr, y_tr = get_xy(train_df, prep)
        X_val, y_val = get_xy(val_df, prep)
        X_te, y_te   = get_xy(test_df, prep)

        label = f"CNN ({order_name})"
        print(f"  Training {label} …")
        m    = get_model("cnn", input_dim=10, n_filters=64, dropout=0.3)
        hist = train_model(
            m, X_tr, y_tr, X_val, y_val,
            imbalance_strategy="weighted",
            lr=1e-3, batch_size=1024, max_epochs=100, patience=10,
            device=DEVICE, verbose=True,
            save_path=str(MODELS_DIR / f"cnn_{order_name}.pt"),
        )
        proba = predict_proba(m, X_te, device=DEVICE)
        auc   = compute_metrics(y_te, proba)["AUROC"]
        ablation[label] = auc
        print(f"  {label} test_AUROC = {auc:.4f}")

    plot_ablation_bar(
        ablation,
        title="Ablation 1: Semantic vs Random Feature Ordering (CNN)",
        save_path=str(FIGURES_DIR / "fig_ablation1_ordering.png"),
    )
    return ablation


# ============================================================
# Step 5 – Ablation 2: CNN vs ResNet (same depth, skip connections)
# ============================================================

def run_ablation_skip(X_tr, y_tr, X_val, y_val, X_te, y_te):
    print("\n── Ablation 2: CNN vs ResNet (skip connections) ─────────────────")
    ablation = {}
    for arch in ["cnn", "resnet"]:
        label = "CNN (semantic)" if arch == "cnn" else "ResNet"
        print(f"  Training {label} …")
        m    = get_model(arch, input_dim=10, n_filters=64, dropout=0.3)
        hist = train_model(
            m, X_tr, y_tr, X_val, y_val,
            imbalance_strategy="weighted",
            lr=1e-3, batch_size=1024, max_epochs=100, patience=10,
            device=DEVICE, verbose=True,
        )
        proba        = predict_proba(m, X_te, device=DEVICE)
        auc          = compute_metrics(y_te, proba)["AUROC"]
        ablation[label] = auc
        print(f"  {label} test_AUROC = {auc:.4f}")

    plot_ablation_bar(
        ablation,
        title="Ablation 2: CNN vs ResNet (Skip-Connection Effect)",
        save_path=str(FIGURES_DIR / "fig_ablation2_skip.png"),
    )
    return ablation


# ============================================================
# Step 6 – Fairness audit
# ============================================================

def run_fairness(test_df, y_te, best_proba, best_name):
    print("\n── Fairness audit ───────────────────────────────────────────────")
    ages = test_df["age"].values
    df_f = fairness_audit(y_te, best_proba, ages)
    print(df_f.to_string(index=False))
    df_f.to_csv(str(RESULTS_DIR / "fairness_audit.csv"), index=False)
    plot_fairness(df_f, model_name=best_name,
                  save_path=str(FIGURES_DIR / "fig_fairness.png"))
    return df_f


# ============================================================
# Main
# ============================================================

def main(csv_path: str):
    # ── Step 1: preprocess ─────────────────────────────────────────────────
    print("\n── Step 1: Preprocessing ────────────────────────────────────────")
    train_df, val_df, test_df = load_and_split(csv_path)

    # Save splits for reproducibility
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        df.to_csv(str(ROOT / "data" / f"{name}.csv"), index=False)

    # Fit preprocessors (semantic & random) on train only
    for order_name, order in [("semantic", SEMANTIC_ORDER), ("random", RANDOM_ORDER)]:
        prep = Preprocessor(feature_order=order).fit(train_df)
        prep.save(str(MODELS_DIR / f"preprocessor_{order_name}.pkl"))

    # Use semantic order for main experiments
    prep_sem = Preprocessor.load(str(MODELS_DIR / "preprocessor_semantic.pkl"))
    X_tr, y_tr   = get_xy(train_df, prep_sem)
    X_val, y_val = get_xy(val_df,   prep_sem)
    X_te,  y_te  = get_xy(test_df,  prep_sem)

    # ── Step 2: XGBoost ────────────────────────────────────────────────────
    xgb_clf, xgb_proba, xgb_test_m = run_xgboost(X_tr, y_tr, X_val, y_val, X_te, y_te)

    # ── Step 3: Neural models ──────────────────────────────────────────────
    neural_results, neural_probas, histories = run_neural_models(
        X_tr, y_tr, X_val, y_val, X_te, y_te
    )

    # ── Collect all test probas for joint plots ────────────────────────────
    all_probas = {"XGBoost": xgb_proba, **neural_probas}
    all_test_m = {"XGBoost": xgb_test_m, **neural_results}

    plot_roc_curves(
        {n: (y_te, p) for n, p in all_probas.items()},
        save_path=str(FIGURES_DIR / "fig_roc_curves.png"),
    )
    plot_pr_curves(
        {n: (y_te, p) for n, p in all_probas.items()},
        save_path=str(FIGURES_DIR / "fig_pr_curves.png"),
    )
    plot_training_curves(
        histories,
        save_path=str(FIGURES_DIR / "fig_training_curves.png"),
    )

    # Best neural model by test AUROC
    best_name  = max(neural_results, key=lambda n: neural_results[n]["AUROC"])
    best_proba = neural_probas[best_name]

    plot_confusion_matrix(
        y_te, best_proba, best_name,
        save_path=str(FIGURES_DIR / "fig_confusion_matrix.png"),
    )
    plot_score_distributions(
        y_te, best_proba, best_name,
        save_path=str(FIGURES_DIR / "fig_score_dist.png"),
    )

    # ── Step 4: Ablation 1 ─────────────────────────────────────────────────
    abl1 = run_ablation_ordering(train_df, val_df, test_df)

    # ── Step 5: Ablation 2 ─────────────────────────────────────────────────
    abl2 = run_ablation_skip(X_tr, y_tr, X_val, y_val, X_te, y_te)

    # ── Step 6: Fairness audit ─────────────────────────────────────────────
    run_fairness(test_df, y_te, best_proba, best_name)

    # ── Save consolidated results ──────────────────────────────────────────
    summary = {}
    for name, m in all_test_m.items():
        summary[name] = {k: (round(v, 6) if isinstance(v, float) else v)
                         for k, v in m.items()}

    with open(str(RESULTS_DIR / "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(str(RESULTS_DIR / "ablation1_ordering.json"), "w") as f:
        json.dump(abl1, f, indent=2)
    with open(str(RESULTS_DIR / "ablation2_skip.json"), "w") as f:
        json.dump(abl2, f, indent=2)

    # ── Final summary table ────────────────────────────────────────────────
    print("\n════════════════════════════════════════════════════════════════")
    print("FINAL TEST-SET RESULTS")
    print("════════════════════════════════════════════════════════════════")
    rows = []
    for name, m in all_test_m.items():
        rows.append({
            "Model":  name,
            "AUROC":  f"{m['AUROC']:.4f}",
            "AUPRC":  f"{m['AUPRC']:.4f}",
            "F1":     f"{m['F1']:.4f}",
            "Brier":  f"{m['Brier']:.4f}",
            "FNR":    f"{m['FNR']:.4f}",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nAll figures saved to  {FIGURES_DIR}/")
    print(f"All results saved to  {RESULTS_DIR}/")
    print(f"All weights saved to  {MODELS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/cs-training.csv",
                        help="Path to cs-training.csv")
    args = parser.parse_args()
    main(args.data)
