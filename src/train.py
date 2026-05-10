"""
train.py
--------
Training loop shared by Transformer, CNN1D, and ResNet1D.

Supported class-imbalance strategies (chosen per-model on validation AUROC):
  'weighted' : BCEWithLogitsLoss(pos_weight = n_neg / n_pos)
  'smote'    : SMOTE oversampling applied before training
  'none'     : unweighted BCE

Early stopping monitors validation AUROC with patience=10 epochs.
Best weights are restored automatically and optionally saved to disk.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
from pathlib import Path


# ---------------------------------------------------------------------------
def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=False)


# ---------------------------------------------------------------------------
def train_model(
    model:              nn.Module,
    X_train:            np.ndarray,
    y_train:            np.ndarray,
    X_val:              np.ndarray,
    y_val:              np.ndarray,
    imbalance_strategy: str   = "weighted",
    lr:                 float = 1e-3,
    batch_size:         int   = 1024,
    max_epochs:         int   = 100,
    patience:           int   = 10,
    weight_decay:       float = 1e-4,
    save_path:          str   = None,
    device:             str   = "cpu",
    verbose:            bool  = True,
) -> dict:
    """
    Train `model` and return a history dict with keys:
      train_loss, val_auroc, best_val_auroc, stopped_epoch.
    Best weights are loaded at the end of training.
    """
    device = torch.device(device)
    model  = model.to(device)

    # ── Imbalance strategy ──────────────────────────────────────────────────
    if imbalance_strategy == "smote":
        sm = SMOTE(random_state=42, k_neighbors=5)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        X_train = X_train.astype(np.float32)
        y_train = y_train.astype(np.float32)
        pos_weight = None
        if verbose:
            print(f"  SMOTE: resampled to {len(y_train):,} rows "
                  f"(pos rate = {y_train.mean():.3f})")
    elif imbalance_strategy == "weighted":
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    else:
        pos_weight = None

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    train_loader = _make_loader(X_train, y_train, batch_size, shuffle=True)
    val_loader   = _make_loader(X_val,   y_val,   batch_size, shuffle=False)

    history = {
        "train_loss":    [],
        "val_auroc":     [],
        "best_val_auroc": 0.0,
        "stopped_epoch":  0,
    }
    best_auroc = 0.0
    no_improve = 0
    best_state = None

    for epoch in range(1, max_epochs + 1):
        # ── Train ────────────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * len(xb)

        train_loss = running_loss / len(X_train)
        scheduler.step()

        # ── Validate ─────────────────────────────────────────────────────
        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                p = torch.sigmoid(model(xb.to(device))).cpu().numpy()
                probs.extend(p)
                labels.extend(yb.numpy())

        val_auroc = roc_auc_score(labels, probs)
        history["train_loss"].append(train_loss)
        history["val_auroc"].append(val_auroc)

        if verbose and epoch % 10 == 0:
            print(f"    epoch {epoch:3d}  loss={train_loss:.4f}  val_AUROC={val_auroc:.4f}")

        # ── Early stopping ────────────────────────────────────────────────
        if val_auroc > best_auroc + 1e-4:
            best_auroc = val_auroc
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"    Early stop at epoch {epoch}  "
                          f"best_AUROC={best_auroc:.4f}")
                history["stopped_epoch"] = epoch
                break

    history["best_val_auroc"] = best_auroc
    if history["stopped_epoch"] == 0:
        history["stopped_epoch"] = max_epochs

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # Optionally save weights
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return history


# ---------------------------------------------------------------------------
def predict_proba(
    model:      nn.Module,
    X:          np.ndarray,
    batch_size: int = 2048,
    device:     str = "cpu",
) -> np.ndarray:
    """Return predicted probabilities for the positive class."""
    device = torch.device(device)
    model  = model.to(device).eval()
    loader = _make_loader(X, np.zeros(len(X), dtype=np.float32), batch_size, shuffle=False)
    probs  = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.extend(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.array(probs, dtype=np.float32)
