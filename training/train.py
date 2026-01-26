"""Train a small neural network classifier on the Iris dataset (PyTorch).

This script is designed to run inside Docker:
- reads datafiles/training.csv
- splits into train/val/test (train file can be re-split as hinted in the HW)
- standardizes features
- trains a simple MLP
- logs accuracy per epoch
- saves the best model to /app/artifacts/model.pt (path configurable)

Model artifact includes:
- state_dict
- label_to_idx / idx_to_label
- feature_mean / feature_std used for standardization
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
# Use non-interactive backend for headless environments / Docker / CI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABEL_COL = "species"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

class MLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 32, out_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    label_to_idx: Dict[str, int]
    idx_to_label: Dict[int, str]
    mean: np.ndarray
    std: np.ndarray


def load_and_prepare(csv_path: Path, seed: int = 42) -> DatasetBundle:
    if not csv_path.exists():
        raise FileNotFoundError(f"Training data file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Basic validation to catch silent data issues early
    for col in FEATURES + [LABEL_COL]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {csv_path}. Found: {list(df.columns)}")

    if df.isna().any().any():
        raise ValueError("Dataset contains NaNs. Please clean the data before training.")

    # Map string labels to integers
    labels = sorted(df[LABEL_COL].unique().tolist())
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    idx_to_label = {i: lab for lab, i in label_to_idx.items()}

    X = df[FEATURES].astype("float32").to_numpy()
    y = df[LABEL_COL].map(label_to_idx).astype("int64").to_numpy()

    # Split: train+val+test from the training.csv
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, random_state=seed, stratify=y_trainval
    )

    # Standardization (fit on train only)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)  # avoid divide-by-zero

    def norm(a: np.ndarray) -> np.ndarray:
        return (a - mean) / std

    return DatasetBundle(
        X_train=norm(X_train),
        y_train=y_train,
        X_val=norm(X_val),
        y_val=y_val,
        X_test=norm(X_test),
        y_test=y_test,
        label_to_idx=label_to_idx,
        idx_to_label=idx_to_label,
        mean=mean.astype("float32"),
        std=std.astype("float32"),
    )


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()


def train_model(
    data: DatasetBundle,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 16,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[MLP, float]:
    """Train MLP and attach history to the returned model as attribute `_training_history`.
    Returns (model, best_val_acc) to preserve existing tests.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MLP(in_dim=len(FEATURES), hidden=32, out_dim=len(data.label_to_idx)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    X_train = torch.from_numpy(data.X_train).to(device)
    y_train = torch.from_numpy(data.y_train).to(device)
    X_val = torch.from_numpy(data.X_val).to(device)
    y_val = torch.from_numpy(data.y_val).to(device)

    n = X_train.size(0)
    best_val_acc = -1.0
    best_state = None

    train_losses: list[float] = []
    val_accs: list[float] = []

    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        # mini-batch SGD
        perm = torch.randperm(n, device=device)
        total_loss = 0.0

        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_train[idx], y_train[idx]

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

            total_loss += loss.item() * xb.size(0)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_acc = accuracy(val_logits, y_val)

        avg_loss = total_loss / n
        train_losses.append(avg_loss)
        val_accs.append(val_acc)

        logging.info("Epoch %03d/%03d | train_loss=%.4f | val_acc=%.4f", epoch, epochs, avg_loss, val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - start
    logging.info("Training finished in %.2f seconds", elapsed)

    if best_state is None:
        raise RuntimeError("Training failed: best_state was never set.")

    model.load_state_dict(best_state)
    # Attach history for downstream plotting / tests
    model._training_history = {
        "train_loss": train_losses,
        "val_acc": val_accs,
        "elapsed_seconds": elapsed,
        "hyperparams": {"epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": seed},
    }
    return model, float(best_val_acc)


def evaluate(model: MLP, data: DatasetBundle, device: str = "cpu") -> float:
    model.eval()
    X_test = torch.from_numpy(data.X_test).to(device)
    y_test = torch.from_numpy(data.y_test).to(device)
    with torch.no_grad():
        logits = model(X_test)
        return float(accuracy(logits, y_test))


def save_artifact(model: MLP, data: DatasetBundle, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "state_dict": model.state_dict(),
        "label_to_idx": data.label_to_idx,
        "idx_to_label": data.idx_to_label,
        "feature_mean": data.mean,
        "feature_std": data.std,
        "features": FEATURES,
        "label_col": LABEL_COL,
    }
    torch.save(artifact, out_path)
    logging.info("Saved trained model artifact: %s", out_path)


def _to_serializable(x: Any) -> Any:
    """Convert numpy / numpy scalar to JSON-serializable Python types."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, dict):
        return {str(k): _to_serializable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_to_serializable(v) for v in x]
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/app/datafiles/training.csv")
    parser.add_argument("--out", type=str, default="/app/artifacts/model.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    out_path = Path(args.out)

    logging.info("Loading dataset: %s", data_path)
    bundle = load_and_prepare(data_path, seed=args.seed)
    logging.info("Dataset sizes | train=%d val=%d test=%d", len(bundle.y_train), len(bundle.y_val), len(bundle.y_test))

    device = "cpu"  # Iris is tiny; CPU is enough and keeps Docker simple

    model, best_val_acc = train_model(
        bundle,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
    )

    test_acc = evaluate(model, bundle, device=device)
    logging.info("Best val accuracy: %.4f", best_val_acc)
    logging.info("Test accuracy: %.4f", test_acc)

    save_artifact(model, bundle, out_path)

    # Create reports
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Classification report + confusion matrix on TEST split
    model.eval()
    X_test = torch.from_numpy(bundle.X_test)
    y_test = bundle.y_test
    with torch.no_grad():
        logits = model(X_test)
        probs = torch.softmax(logits, dim=1).numpy()
        pred_idx = probs.argmax(axis=1)

    from sklearn.metrics import classification_report, confusion_matrix

    clf_report = classification_report(y_test, pred_idx, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, pred_idx)

    metrics = {
        "dataset_sizes": {"train": int(len(bundle.y_train)), "val": int(len(bundle.y_val)), "test": int(len(bundle.y_test))},
        "training_time_seconds": float(model._training_history.get("elapsed_seconds", 0.0)),
        "hyperparameters": model._training_history.get("hyperparams", {}),
        "best_val_accuracy": float(best_val_acc),
        "test_accuracy": float(test_acc),
        "per_class": clf_report,
    }

    metrics_path = reports_dir / "metrics.json"
    import json
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(_to_serializable(metrics), fh, indent=2)
    logging.info("Saved metrics JSON to %s", metrics_path)

    # Confusion matrix plot
    try:
        labels = [bundle.idx_to_label[i] for i in sorted(bundle.idx_to_label.keys())]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix on TEST")
        fig.colorbar(im, ax=ax)
        cm_path = reports_dir / "confusion_matrix.png"
        fig.tight_layout()
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        logging.info("Saved confusion matrix to %s", cm_path)
    except Exception as e:
        logging.exception("Failed to plot confusion matrix: %s", e)

    # Learning curve (train loss and val accuracy)
    try:
        hist = model._training_history
        epochs = list(range(1, 1 + len(hist["train_loss"])))
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(epochs, hist["train_loss"], label="train_loss", color="tab:blue")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Train loss", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(epochs, hist["val_acc"], label="val_acc", color="tab:orange")
        ax2.set_ylabel("Val accuracy", color="tab:orange")
        ax1.set_title("Learning curve (loss & val acc)")
        ax1.grid(alpha=0.3)
        # combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
        lc_path = reports_dir / "learning_curve.png"
        fig.tight_layout()
        fig.savefig(lc_path, dpi=150)
        plt.close(fig)
        logging.info("Saved learning curve to %s", lc_path)
    except Exception as e:
        logging.exception("Failed to plot learning curve: %s", e)


if __name__ == "__main__":
    main()
