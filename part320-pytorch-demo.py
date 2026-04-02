#!/usr/bin/env python3
"""
Step 9: Student Syntax Demo (PyTorch only, no sklearn)

Creates a realistic tabular classification dataset with:
- numeric + categorical features
- missing values
- multiple feature scales

Then:
- manually preprocesses data
- trains an MLP in PyTorch
- performs randomized hyperparameter search (without sklearn)
- evaluates on a held-out test set
- saves diagnostics:
    * confusion matrix
    * ROC curve
    * precision-recall curve
    * training curves
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------
# Reproducibility
# ---------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ARTIFACT_DIR = "step9_outputs"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------
# Data generation
# ---------------------------

def generate_dataset(n: int = 3200) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    age = rng.integers(18, 75, size=n).astype(float)
    income = rng.normal(65000, 22000, size=n)
    sessions = rng.gamma(shape=2.5, scale=8.0, size=n)
    balance = rng.normal(1200, 850, size=n)
    debt_ratio = rng.beta(2.0, 5.0, size=n)
    score = rng.normal(610, 85, size=n)
    distance = rng.exponential(scale=18.0, size=n)
    noise_a = rng.normal(0, 1, size=n)
    noise_b = rng.normal(0, 1, size=n)

    region = rng.choice(["north", "south", "east", "west"], size=n, p=[0.22, 0.28, 0.25, 0.25])
    channel = rng.choice(["web", "mobile", "phone"], size=n, p=[0.55, 0.30, 0.15])
    segment = rng.choice(["standard", "plus", "vip"], size=n, p=[0.62, 0.28, 0.10])

    # Nonlinear logit with interactions
    region_map = {"north": 0.25, "south": -0.05, "east": 0.10, "west": -0.10}
    channel_map = {"web": 0.05, "mobile": 0.18, "phone": -0.22}
    segment_map = {"standard": -0.12, "plus": 0.18, "vip": 0.42}

    log_income = np.log(np.clip(income, 1000, None))
    nonlinear_term = 0.8 * np.sin(sessions / 6.0) + 0.6 * np.tanh((score - 600) / 120.0)
    interaction = 1.4 * ((debt_ratio > 0.35) & (balance < 900)).astype(float)
    interaction -= 1.0 * ((segment == "vip") & (score > 680)).astype(float)

    logit = (
        -7.4
        + 0.018 * age
        + 0.42 * log_income
        + 0.06 * sessions
        - 0.0011 * np.clip(balance, -500, 4000)
        - 2.6 * debt_ratio
        + 0.006 * score
        - 0.02 * distance
        + nonlinear_term
        + interaction
        + np.vectorize(region_map.get)(region)
        + np.vectorize(channel_map.get)(channel)
        + np.vectorize(segment_map.get)(segment)
        + 0.15 * noise_a
        - 0.08 * noise_b
    )

    probs = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, probs)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "sessions": sessions,
            "balance": balance,
            "debt_ratio": debt_ratio,
            "score": score,
            "distance": distance,
            "noise_a": noise_a,
            "noise_b": noise_b,
            "region": region,
            "channel": channel,
            "segment": segment,
            "target": target,
        }
    )

    # Intentional missingness
    for col, frac in [("income", 0.08), ("balance", 0.10), ("score", 0.06), ("region", 0.05), ("segment", 0.07)]:
        mask = rng.random(n) < frac
        df.loc[mask, col] = np.nan

    return df


# ---------------------------
# Split utilities
# ---------------------------

def stratified_split_indices(y: np.ndarray, train_frac: float, val_frac: float, seed: int = SEED):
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
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]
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
# Manual preprocessing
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
# Metrics (manual, no sklearn)
# ---------------------------

def binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, tn, fp, fn


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def precision_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, _, fp, _ = binary_confusion(y_true, y_pred)
    denom = tp + fp
    return float(tp / denom) if denom else 0.0


def recall_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, _, _, fn = binary_confusion(y_true, y_pred)
    denom = tp + fn
    return float(tp / denom) if denom else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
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
    return float(np.trapz(y[order], x[order]))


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
    thresholds = []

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
    return float(np.trapz(precision[order], recall[order]))


def classification_report_manual(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    tp, tn, fp, fn = binary_confusion(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    lines = [
        "Classification Report (binary)",
        "-" * 38,
        f"Accuracy : {acc:0.4f}",
        f"Precision: {prec:0.4f}",
        f"Recall   : {rec:0.4f}",
        f"F1       : {f1:0.4f}",
        "",
        f"TP={tp}  FP={fp}",
        f"FN={fn}  TN={tn}",
    ]
    return "\n".join(lines)


# ---------------------------
# Model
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


# ---------------------------
# Training
# ---------------------------

def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(tx, ty)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate_scores(model: nn.Module, loader: DataLoader):
    model.eval()
    all_probs = []
    all_y = []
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
    config: Dict,
):
    train_loader = make_loader(x_train, y_train, config["batch_size"], shuffle=True)
    val_loader = make_loader(x_val, y_val, 1024, shuffle=False)

    model = MLP(
        input_dim=x_train.shape[1],
        hidden_dims=config["hidden_dims"],
        dropout=config["dropout"],
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_state = None
    best_val_auc = -1.0
    best_epoch = -1
    patience = config["patience"]
    epochs_since_improve = 0

    for epoch in range(config["epochs"]):
        model.train()
        losses = []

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

        # Validation loss
        model.eval()
        val_losses = []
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


def sample_config(rng: np.random.Generator) -> Dict:
    hidden_options = [(32,), (64,), (64, 32), (128, 64), (128, 64, 32)]
    batch_options = [32, 64, 128]
    dropout_options = [0.0, 0.1, 0.2, 0.3]
    lr = 10 ** rng.uniform(-3.3, -2.1)
    weight_decay = 10 ** rng.uniform(-6.0, -3.0)

    return {
        "hidden_dims": list(hidden_options[int(rng.integers(0, len(hidden_options)))]),
        "dropout": float(dropout_options[int(rng.integers(0, len(dropout_options)))]),
        "batch_size": int(batch_options[int(rng.integers(0, len(batch_options)))]),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "epochs": 60,
        "patience": 10,
    }


# ---------------------------
# Plotting
# ---------------------------

def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: str):
    tp, tn, fp, fn = binary_confusion(y_true, y_pred)
    mat = np.array([[tn, fp], [fn, tp]])

    plt.figure(figsize=(5, 4))
    plt.imshow(mat)
    plt.xticks([0, 1], ["Pred 0", "Pred 1"])
    plt.yticks([0, 1], ["True 0", "True 1"])
    plt.title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(mat[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_roc_curve(y_true: np.ndarray, scores: np.ndarray, path: str):
    fpr, tpr, _ = roc_curve_manual(y_true, scores)
    auc = roc_auc_score_manual(y_true, scores)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:0.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_pr_curve(y_true: np.ndarray, scores: np.ndarray, path: str):
    recall, precision, _ = precision_recall_curve_manual(y_true, scores)
    ap = average_precision_manual(y_true, scores)

    plt.figure(figsize=(5, 4))
    plt.plot(recall, precision, label=f"AP = {ap:0.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_training_curves(history: Dict[str, List[float]], path: str):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


# ---------------------------
# Main workflow
# ---------------------------

def main():
    print(f"Using device: {DEVICE}")

    df = generate_dataset(n=3200)
    csv_path = os.path.join(ARTIFACT_DIR, "tabular_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved dataset to {csv_path}")

    target = df["target"].to_numpy().astype(int)
    train_idx, val_idx, test_idx = stratified_split_indices(target, train_frac=0.60, val_frac=0.20)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    numeric_cols = ["age", "income", "sessions", "balance", "debt_ratio", "score", "distance", "noise_a", "noise_b"]
    categorical_cols = ["region", "channel", "segment"]

    pre = TabularPreprocessor(numeric_cols=numeric_cols, categorical_cols=categorical_cols).fit(train_df)

    x_train = pre.transform(train_df)
    x_val = pre.transform(val_df)
    x_test = pre.transform(test_df)
    y_train = train_df["target"].to_numpy().astype(np.float32)
    y_val = val_df["target"].to_numpy().astype(np.float32)
    y_test = test_df["target"].to_numpy().astype(np.float32)

    print(f"Train shape: {x_train.shape}")
    print(f"Validation shape: {x_val.shape}")
    print(f"Test shape: {x_test.shape}")

    rng = np.random.default_rng(SEED)
    trials = 8
    best = None
    results = []

    print("\nRandomized hyperparameter search (PyTorch only)")
    for i in range(trials):
        cfg = sample_config(rng)
        model, history, best_val_auc, best_epoch = train_one_model(x_train, y_train, x_val, y_val, cfg)
        record = {
            "trial": i + 1,
            "config": cfg,
            "best_val_auc": best_val_auc,
            "best_epoch": best_epoch,
            "model": model,
            "history": history,
        }
        results.append(record)
        print(f"Trial {i+1:02d}: val_auc={best_val_auc:0.4f}  config={cfg}")
        if best is None or best_val_auc > best["best_val_auc"]:
            best = record

    print("\nBest configuration")
    print(best["config"])
    print(f"Best validation AUC: {best['best_val_auc']:0.4f} at epoch {best['best_epoch'] + 1}")

    test_loader = make_loader(x_test, y_test, 1024, shuffle=False)
    y_true, y_prob, y_pred = evaluate_scores(best["model"], test_loader)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score_manual(y_true, y_prob),
        "avg_precision": average_precision_manual(y_true, y_prob),
    }

    print("\nTest metrics")
    for k, v in metrics.items():
        print(f"{k:>14}: {v:0.4f}")

    report = classification_report_manual(y_true, y_pred)
    print()
    print(report)

    save_confusion_matrix(y_true, y_pred, os.path.join(ARTIFACT_DIR, "confusion_matrix.png"))
    save_roc_curve(y_true, y_prob, os.path.join(ARTIFACT_DIR, "roc_curve.png"))
    save_pr_curve(y_true, y_prob, os.path.join(ARTIFACT_DIR, "precision_recall_curve.png"))
    save_training_curves(best["history"], os.path.join(ARTIFACT_DIR, "training_curves.png"))

    with open(os.path.join(ARTIFACT_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("Best config:\n")
        f.write(str(best["config"]) + "\n\n")
        f.write("Metrics:\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:0.6f}\n")
        f.write("\n")
        f.write(report + "\n")

    print(f"\nSaved outputs in: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
