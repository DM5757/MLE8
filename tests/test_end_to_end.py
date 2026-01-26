from pathlib import Path
import pandas as pd
import torch

from training.train import load_and_prepare, train_model, save_artifact

import inference.run_inference as ri

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_quick_train_and_infer(tmp_path):
    # Train a tiny model for 2 epochs and save to tmp_path
    data_path = REPO_ROOT / "datafiles" / "training.csv"
    bundle = load_and_prepare(data_path, seed=42)
    model, _ = train_model(bundle, epochs=2, lr=1e-2, batch_size=16, seed=42, device="cpu")

    model_path = tmp_path / "model.pt"
    save_artifact(model, bundle, model_path)
    assert model_path.exists()

    # Run inference using the saved artifact (reuse inference module functions)
    inf_csv = REPO_ROOT / "datafiles" / "inference.csv"
    assert inf_csv.exists()

    artifact = ri.load_artifact(model_path)
    features = artifact["features"]
    idx_to_label = artifact["idx_to_label"]
    mean = artifact["feature_mean"]
    std = artifact["feature_std"]

    df = pd.read_csv(inf_csv)
    X = df[features].astype("float32").to_numpy()
    # standardize (reuse function)
    Xn = ri.standardize(X, mean, std)

    # recreate MLP structure used by inference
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

    model2 = MLP(in_dim=len(features), hidden=32, out_dim=len(idx_to_label))
    model2.load_state_dict(artifact["state_dict"])
    model2.eval()
    with torch.no_grad():
        logits = model2(torch.from_numpy(Xn))
        probs = torch.softmax(logits, dim=1).numpy()
        pred_idx = probs.argmax(axis=1)

    preds = [idx_to_label[int(i)] for i in pred_idx]
    out_df = df.copy()
    out_df["predicted_species"] = preds
    out_df["confidence"] = probs.max(axis=1)

    out_file = tmp_path / "predictions.csv"
    out_df.to_csv(out_file, index=False)

    assert out_file.exists()
    got = pd.read_csv(out_file)
    assert "predicted_species" in got.columns
    assert "confidence" in got.columns
