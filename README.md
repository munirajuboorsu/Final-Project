# Credit Risk Prediction with 1D Convolutional, Residual, and Transformer Networks

**Course:** SP26 - COMP-690-AH2  
**Author:** Muniraju Boorsu  
**Instructor:** John Glossner

---

## Project Overview

This project compares four models on the Kaggle *Give Me Some Credit* dataset (150,000
borrower records, binary default label, ~6.7% positive rate):

| Model | Architecture |
|---|---|
| XGBoost | Gradient-boosted trees (non-deep baseline) |
| Transformer | TabTransformer — per-feature token embedding + self-attention |
| CNN (1D) | Two Conv1d layers over semantically ordered features |
| ResNet (1D) | Same depth as CNN with residual skip connections |

Two controlled ablations are included:
- **Ablation 1** – CNN with semantic vs. random feature ordering
- **Ablation 2** – CNN vs. ResNet (isolates skip-connection effect)

A fairness audit breaks down AUROC and FNR by borrower age group.

---

## Repository Structure

```
credit_risk_project/
├── data/
│   ├── cs-training.csv          ← place the Kaggle dataset here
│   ├── train.csv                ← auto-generated after running preprocess
│   ├── val.csv
│   └── test.csv
├── src/
│   ├── preprocess.py            ← data loading, splitting, scaling
│   ├── models.py                ← TabTransformer, CNN1D, ResNet1D
│   ├── train.py                 ← training loop, early stopping, SMOTE
│   ├── evaluate.py              ← metrics + all figures
│   └── run_experiments.py       ← master end-to-end script
├── models/                      ← saved weights (.pt) and preprocessors (.pkl)
├── results/                     ← metrics_summary.json, ablation JSONs, fairness CSV
├── figures/                     ← all PNG plots
├── configs/
│   └── config.yaml              ← all hyperparameters
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd credit_risk_project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
GPU is not required; all experiments run on CPU in ~30–60 minutes.

### 3. Get the data
Download `cs-training.csv` from the Kaggle competition:  
https://www.kaggle.com/c/GiveMeSomeCredit/data

Place the file at:
```
data/cs-training.csv
```

---

## Running the Full Pipeline

```bash
python src/run_experiments.py --data data/cs-training.csv
```

This single command will:
1. Split data into train / val / test (70 / 15 / 15, stratified)
2. Fit preprocessors (imputation + winsorization + scaling) on train only
3. Train XGBoost with early stopping
4. Train Transformer, CNN, ResNet with three imbalance strategies each; select best
5. Run Ablation 1 (semantic vs random ordering)
6. Run Ablation 2 (CNN vs ResNet)
7. Run fairness audit
8. Save all figures to `figures/` and metrics to `results/`

### Individual steps
```bash
# Preprocess only (creates data/train.csv, val.csv, test.csv)
python src/preprocess.py data/cs-training.csv
```

---

## Key Hyperparameters

See `configs/config.yaml` for all settings. Key values:

| Parameter | Value |
|---|---|
| Train / Val / Test split | 70% / 15% / 15% |
| Random seed | 42 |
| Batch size | 1024 |
| Max epochs | 100 |
| Early stopping patience | 10 epochs (val AUROC) |
| Learning rate | 0.001 (Adam + cosine annealing) |
| Transformer: d_model / heads / layers | 32 / 4 / 2 |
| CNN / ResNet n_filters | 64 |
| XGBoost n_estimators | 500 |

---

## Outputs

After running, you will find:

**`results/metrics_summary.json`** – AUROC, AUPRC, F1, Brier, FNR for all models on the test set  
**`results/ablation1_ordering.json`** – Ablation 1 AUROC comparison  
**`results/ablation2_skip.json`** – Ablation 2 AUROC comparison  
**`results/fairness_audit.csv`** – Per-age-group AUROC and FNR  

**`figures/fig_roc_curves.png`** – ROC curves for all models  
**`figures/fig_pr_curves.png`** – Precision-Recall curves  
**`figures/fig_training_curves.png`** – Val AUROC vs epoch  
**`figures/fig_ablation1_ordering.png`** – Ablation 1 bar chart  
**`figures/fig_ablation2_skip.png`** – Ablation 2 bar chart  
**`figures/fig_fairness.png`** – Fairness audit bar chart  
**`figures/fig_confusion_matrix.png`** – Confusion matrix (best model)  
**`figures/fig_score_dist.png`** – Score distributions (best model)  
**`figures/fig_xgb_importance.png`** – XGBoost feature importances  

---

## Reproducing Saved Results

If saved model weights are present in `models/`, you can skip training and run evaluation only:

```python
import torch
from src.models import get_model
from src.preprocess import Preprocessor
import pandas as pd

prep  = Preprocessor.load("models/preprocessor_semantic.pkl")
model = get_model("resnet", input_dim=10)
model.load_state_dict(torch.load("models/resnet.pt", map_location="cpu"))
model.eval()
```

---

## Data Source

Kaggle. (2011). *Give Me Some Credit* [Dataset].  
https://www.kaggle.com/c/GiveMeSomeCredit

---

## References

- Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press.
- Huang, X., et al. (2020). TabTransformer. arXiv:2012.06678.
- Grinsztajn et al. (2022). Why tree-based models still outperform deep learning on tabular data. NeurIPS.
- Shwartz-Ziv & Armon (2022). Tabular data: Deep learning is not all you need. *Information Fusion*.
- Barocas & Hardt (2019). *Fairness and Machine Learning*. fairmlbook.org.
