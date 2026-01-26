"""Run batch inference in Docker.

Reads:
- /app/datafiles/inference.csv
- /app/artifacts/model.pt

Writes:
- /app/outputs/predictions.csv

If the model artifact is missing, we raise a clear error.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def load_artifact(model_path: Path) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. " 
            "Run the training container first (or mount the artifacts/ folder)." 
        )
    return torch.load(model_path, map_location="cpu")


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std = np.where(std == 0.0, 1.0, std)
    return (X - mean) / std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/app/datafiles/inference.csv")
    parser.add_argument("--model", type=str, default="/app/artifacts/model.pt")
    parser.add_argument("--out", type=str, default="/app/outputs/predictions.csv")
    args = parser.parse_args()

    data_path = Path(args.data)
    model_path = Path(args.model)
    out_path = Path(args.out)

    if not data_path.exists():
        raise FileNotFoundError(f"Inference data file not found: {data_path}")

    artifact = load_artifact(model_path)

    features: List[str] = artifact["features"]
    idx_to_label = artifact["idx_to_label"]
    mean = np.array(artifact["feature_mean"], dtype=np.float32)
    std = np.array(artifact["feature_std"], dtype=np.float32)

    df = pd.read_csv(data_path)
    missing = set(features) - set(df.columns)
    if missing:
        raise ValueError(f"Inference data is missing required columns: {missing}")

    X = df[features].astype("float32").to_numpy()
    Xn = standardize(X, mean, std)

    # Recreate model structure
    import torch.nn as nn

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

    model = MLP(in_dim=len(features), hidden=32, out_dim=len(idx_to_label))
    model.load_state_dict(artifact["state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(Xn))
        probs = torch.softmax(logits, dim=1).numpy()
        pred_idx = probs.argmax(axis=1)

    preds = [idx_to_label[int(i)] for i in pred_idx]

    out_df = df.copy()
    out_df["predicted_species"] = preds
    out_df["confidence"] = probs.max(axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    logging.info("Inference complete. Saved predictions to %s", out_path)
    logging.info("Preview:\n%s", out_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
