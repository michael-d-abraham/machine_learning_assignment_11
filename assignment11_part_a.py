#!/usr/bin/env python3
"""
Assignment 11 – Part A: Tabular binary classification with Logistic Regression baseline,
small PyTorch MLP, one architecture variation, validation-based selection, single test evaluation.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------
# Reproducibility
# ---------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "saas_customer_churn_mlp.csv"
ARTIFACT_DIR = SCRIPT_DIR / "assignment11_part_a_outputs"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Column definitions from feature_dictionary.md
NUMERIC_COLS = [
    "tenure_months",
    "monthly_active_days",
    "avg_session_minutes",
    "support_tickets_90d",
    "team_size",
    "integrations_connected",
    "training_hours_last_90d",
    "nps_score",
    "billing_failures_6m",
    "usage_drop_pct_30d",
]
CATEGORICAL_COLS = [
    "plan_tier",
    "contract_type",
    "industry",
    "region",
    "onboarding_quality",
    "advanced_features_enabled",
]
TARGET_COL = "churn_risk"

TRAIN_FRAC = 0.60
VAL_FRAC = 0.20

MLP_CONFIG_BASE = {
    "hidden_dims": [32, 16],
    "dropout": 0.0,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 60,
    "patience": 10,
}

MLP_CONFIG_VARIATION = {
    **MLP_CONFIG_BASE,
    "hidden_dims": [64, 32],
}


# ---------------------------
# Split utilities
# ---------------------------


def stratified_split_indices(
    y: np.ndarray, train_frac: float, val_frac: float, seed: int = SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    def split_class(indices: np.ndarray):
        n = len(indices)
        n_train = int(round(train_frac * n))
        n_val = int(round(val_frac * n))
        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]
        return train_idx, val_idx, test_idx

    tr0, va0, te0 = split_class(idx0)
    tr1, va1, te1 = split_class(idx1)

    train_idx = np.concatenate([tr0, tr1])
    val_idx = np.concatenate([va0, va1])
    test_idx = np.concatenate([te0, te1])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


# ---------------------------
# Preprocessing (fit on train only)
# ---------------------------


@dataclass
class TabularPreprocessor:
    numeric_cols: List[str]
    categorical_cols: List[str]
    numeric_fill_: Dict[str, float] | None = None
    numeric_mean_: Dict[str, float] | None = None
    numeric_std_: Dict[str, float] | None = None
    cat_fill_: Dict[str, str] | None = None
    cat_levels_: Dict[str, List[str]] | None = None
    feature_names_: List[str] | None = None

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self.numeric_fill_ = {}
        self.numeric_mean_ = {}
        self.numeric_std_ = {}
        self.cat_fill_ = {}
        self.cat_levels_ = {}
        self.feature_names_ = []

        for col in self.numeric_cols:
            filled = float(df[col].median())
            series = df[col].fillna(filled).astype(float)
            mean = float(series.mean())
            std = float(series.std(ddof=0))
            if std < 1e-8:
                std = 1.0
            self.numeric_fill_[col] = filled
            self.numeric_mean_[col] = mean
            self.numeric_std_[col] = std
            self.feature_names_.append(col)

        for col in self.categorical_cols:
            mode_series = df[col].dropna()
            fill = str(mode_series.mode().iloc[0]) if len(mode_series) > 0 else "missing"
            values = df[col].fillna(fill).astype(str)
            levels = sorted(values.unique().tolist())
            self.cat_fill_[col] = fill
            self.cat_levels_[col] = levels
            self.feature_names_.extend([f"{col}={lvl}" for lvl in levels])

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts: List[np.ndarray] = []

        for col in self.numeric_cols:
            vals = df[col].fillna(self.numeric_fill_[col]).astype(float).to_numpy()
            vals = (vals - self.numeric_mean_[col]) / self.numeric_std_[col]
            parts.append(vals.reshape(-1, 1))

        for col in self.categorical_cols:
            vals = df[col].fillna(self.cat_fill_[col]).astype(str).to_numpy()
            levels = self.cat_levels_[col]
            arr = np.zeros((len(vals), len(levels)), dtype=np.float32)
            level_to_index = {lvl: i for i, lvl in enumerate(levels)}
            fallback = 0
            for i, v in enumerate(vals):
                j = level_to_index.get(v, fallback)
                arr[i, j] = 1.0
            parts.append(arr)

        return np.concatenate(parts, axis=1).astype(np.float32)


# ---------------------------
# Metrics (manual, aligned with part320-pytorch-demo)
# ---------------------------


def binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, tn, fp, fn


def accuracy_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def precision_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, _, fp, _ = binary_confusion(y_true, y_pred)
    denom = tp + fp
    return float(tp / denom) if denom else 0.0


def recall_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, _, _, fn = binary_confusion(y_true, y_pred)
    denom = tp + fn
    return float(tp / denom) if denom else 0.0


def f1_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    p = precision_score_manual(y_true, y_pred)
    r = recall_score_manual(y_true, y_pred)
    denom = p + r
    return float(2 * p * r / denom) if denom else 0.0


def roc_curve_manual(y_true: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores)
    y = y_true[order]
    s = scores[order]
    p = (y == 1).sum()
    n = (y == 0).sum()

    tpr = [0.0]
    fpr = [0.0]
    thresholds = [np.inf]

    tp = 0
    fp = 0
    i = 0
    while i < len(y):
        thresh = s[i]
        while i < len(y) and s[i] == thresh:
            if y[i] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr.append(tp / p if p else 0.0)
        fpr.append(fp / n if n else 0.0)
        thresholds.append(thresh)

    return np.array(fpr), np.array(tpr), np.array(thresholds)


def auc_trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x)
    integrate = getattr(np, "trapezoid", np.trapz)
    return float(integrate(y[order], x[order]))


def roc_auc_score_manual(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve_manual(y_true, scores)
    return auc_trapezoid(fpr, tpr)


def precision_recall_curve_manual(y_true: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores)
    y = y_true[order]
    s = scores[order]
    p = (y == 1).sum()

    precision = [1.0]
    recall = [0.0]
    thresholds: List[float] = []

    tp = 0
    fp = 0
    i = 0
    while i < len(y):
        thresh = s[i]
        while i < len(y) and s[i] == thresh:
            if y[i] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / p if p else 0.0
        precision.append(prec)
        recall.append(rec)
        thresholds.append(thresh)

    return np.array(recall), np.array(precision), np.array(thresholds)


def average_precision_manual(y_true: np.ndarray, scores: np.ndarray) -> float:
    recall, precision, _ = precision_recall_curve_manual(y_true, scores)
    order = np.argsort(recall)
    integrate = getattr(np, "trapezoid", np.trapz)
    return float(integrate(precision[order], recall[order]))


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(int)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score_manual(y_true, preds),
        "precision": precision_score_manual(y_true, preds),
        "recall": recall_score_manual(y_true, preds),
        "f1": f1_score_manual(y_true, preds),
        "roc_auc": roc_auc_score_manual(y_true, probs),
        "avg_precision": average_precision_manual(y_true, probs),
    }


# ---------------------------
# MLP
# ---------------------------


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float):
        super().__init__()
        layers: List[nn.Module] = []
        current = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(current, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current = h
        layers.append(nn.Linear(current, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(tx, ty)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate_scores(model: nn.Module, loader: DataLoader):
    model.eval()
    all_probs: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_y.append(yb.numpy())
    probs = np.concatenate(all_probs)
    y = np.concatenate(all_y).astype(int)
    preds = (probs >= 0.5).astype(int)
    return y, probs, preds


def train_one_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: Dict[str, Any],
):
    train_loader = make_loader(x_train, y_train, config["batch_size"], shuffle=True)
    val_loader = make_loader(x_val, y_val, 1024, shuffle=False)

    model = MLP(
        input_dim=x_train.shape[1],
        hidden_dims=list(config["hidden_dims"]),
        dropout=float(config["dropout"]),
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_state = None
    best_val_auc = -1.0
    best_epoch = -1
    patience = int(config["patience"])
    epochs_since_improve = 0

    for epoch in range(int(config["epochs"])):
        model.train()
        losses: List[float] = []

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        train_loss = float(np.mean(losses)) if losses else math.nan

        model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                logits = model(xb)
                val_loss = criterion(logits, yb)
                val_losses.append(float(val_loss.item()))
        mean_val_loss = float(np.mean(val_losses)) if val_losses else math.nan

        y_val_true, y_val_prob, _ = evaluate_scores(model, val_loader)
        val_auc = roc_auc_score_manual(y_val_true, y_val_prob)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(mean_val_loss)
        history["val_auc"].append(val_auc)

        if val_auc > best_val_auc + 1e-6:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if epochs_since_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_val_auc, best_epoch


def save_training_curves(history: Dict[str, List[float]], path: Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def evaluate_logistic_regression(
    model: LogisticRegression, x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    probs = model.predict_proba(x)[:, 1]
    y_true = y.astype(int)
    return y_true, probs


def main() -> None:
    print(f"Device: {DEVICE}")
    print(f"Loading {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    y_all = df[TARGET_COL].to_numpy().astype(int)
    train_idx, val_idx, test_idx = stratified_split_indices(
        y_all, TRAIN_FRAC, VAL_FRAC, seed=SEED
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    pre = TabularPreprocessor(
        numeric_cols=NUMERIC_COLS, categorical_cols=CATEGORICAL_COLS
    ).fit(train_df)

    x_train = pre.transform(train_df)
    x_val = pre.transform(val_df)
    x_test = pre.transform(test_df)
    y_train = train_df[TARGET_COL].to_numpy().astype(np.float32)
    y_val = val_df[TARGET_COL].to_numpy().astype(np.float32)
    y_test = test_df[TARGET_COL].to_numpy().astype(np.float32)

    print(f"Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

    # --- Baseline: Logistic Regression ---
    lr_model = LogisticRegression(max_iter=5000, solver="lbfgs")
    lr_model.fit(x_train, y_train.astype(int))

    y_val_lr, probs_val_lr = evaluate_logistic_regression(lr_model, x_val, y_val)
    metrics_val_lr = compute_binary_metrics(y_val_lr, probs_val_lr)

    # --- MLP base [32, 16] ---
    model_base, hist_base, best_auc_base, best_ep_base = train_one_model(
        x_train, y_train, x_val, y_val, MLP_CONFIG_BASE
    )
    val_loader = make_loader(x_val, y_val, 1024, shuffle=False)
    y_val_b, probs_val_b, _ = evaluate_scores(model_base, val_loader)
    metrics_val_mlp_base = compute_binary_metrics(y_val_b, probs_val_b)
    save_training_curves(
        hist_base, ARTIFACT_DIR / "training_curves_mlp_base.png"
    )
    print(
        f"MLP base: best val ROC-AUC={best_auc_base:.4f} at epoch {best_ep_base + 1}"
    )

    # --- MLP variation [64, 32] ---
    model_var, hist_var, best_auc_var, best_ep_var = train_one_model(
        x_train, y_train, x_val, y_val, MLP_CONFIG_VARIATION
    )
    val_loader_var = make_loader(x_val, y_val, 1024, shuffle=False)
    y_val_v, probs_val_v, _ = evaluate_scores(model_var, val_loader_var)
    metrics_val_mlp_var = compute_binary_metrics(y_val_v, probs_val_v)
    save_training_curves(
        hist_var, ARTIFACT_DIR / "training_curves_mlp_variation.png"
    )
    print(
        f"MLP variation: best val ROC-AUC={best_auc_var:.4f} at epoch {best_ep_var + 1}"
    )

    # --- Model selection (validation ROC-AUC only) ---
    candidates: List[Tuple[str, float, Any, str]] = [
        ("logistic_regression", metrics_val_lr["roc_auc"], lr_model, "sklearn"),
        ("mlp_base_[32,16]", metrics_val_mlp_base["roc_auc"], model_base, "torch"),
        ("mlp_variation_[64,32]", metrics_val_mlp_var["roc_auc"], model_var, "torch"),
    ]
    best_name, best_val_auc_sel, best_model, best_kind = max(
        candidates, key=lambda t: t[1]
    )

    print("\n=== Validation comparison (selection metric: ROC-AUC) ===")
    for name, auc, _, _ in sorted(candidates, key=lambda t: -t[1]):
        print(f"  {name}: val ROC-AUC = {auc:.4f}")
    print(f"\nSelected model: {best_name} (val ROC-AUC = {best_val_auc_sel:.4f})")

    # --- Final test evaluation (once) ---
    y_test_true = y_test.astype(int)
    if best_kind == "sklearn":
        _, probs_test = evaluate_logistic_regression(best_model, x_test, y_test)
    else:
        test_loader = make_loader(x_test, y_test, 1024, shuffle=False)
        y_test_true, probs_test, _ = evaluate_scores(best_model, test_loader)

    metrics_test_final = compute_binary_metrics(y_test_true, probs_test)

    print("\n=== Final test metrics (selected model only) ===")
    for k, v in metrics_test_final.items():
        print(f"  {k}: {v:.4f}")

    # Also report validation/test for LR and both MLPs for the write-up (test for non-winners is optional per plan; we only print final test for winner — but assignment deliverable asks baseline + MLP test in narrative; plan says test once for selected. We store val metrics table in report file.)

    report_lines = [
        "Assignment 11 – Part A Results",
        "=" * 40,
        "",
        "Validation metrics (all models)",
        "-" * 40,
    ]
    for label, m in [
        ("Logistic Regression", metrics_val_lr),
        ("MLP base [32,16]", metrics_val_mlp_base),
        ("MLP variation [64,32]", metrics_val_mlp_var),
    ]:
        report_lines.append(label)
        for k, v in m.items():
            report_lines.append(f"  {k}: {v:.6f}")
        report_lines.append("")

    report_lines.extend(
        [
            f"Selected by validation ROC-AUC: {best_name}",
            "",
            "Final test metrics (selected model only)",
            "-" * 40,
        ]
    )
    for k, v in metrics_test_final.items():
        report_lines.append(f"  {k}: {v:.6f}")

    report_lines.extend(
        [
            "",
            "Reflection",
            "-" * 40,
            "The linear baseline (logistic regression) captures main effects on scaled tabular inputs but "
            "cannot represent nonlinear interactions; a small ReLU MLP can fit more complex boundaries.",
            "Increasing hidden sizes from [32,16] to [64,32] raises model capacity; validation ROC-AUC and "
            "the loss curves show whether that extra capacity generalizes or begins to overfit (train loss "
            "falling faster than validation loss).",
            "Median/mode imputation and scaling fit only on training data prevent leakage; stratification keeps "
            "class proportions stable across splits.",
            "",
            f"Artifacts: {ARTIFACT_DIR}",
        ]
    )

    report_path = ARTIFACT_DIR / "report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nSaved report and plots under: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
