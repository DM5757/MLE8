from pathlib import Path
import torch

from training.train import load_and_prepare, train_model, evaluate, save_artifact

REPO_ROOT = Path(__file__).resolve().parents[1]

def test_model_trains_and_saves(tmp_path):
    data_path = REPO_ROOT / "datafiles" / "training.csv"
    bundle = load_and_prepare(data_path, seed=123)

    # very short training for a smoke test
    model, _ = train_model(bundle, epochs=3, lr=1e-2, batch_size=16, seed=123, device="cpu")
    acc = evaluate(model, bundle, device="cpu")
    assert 0.5 <= acc <= 1.0  # should learn something quickly on Iris

    out = tmp_path / "model.pt"
    save_artifact(model, bundle, out)
    assert out.exists()
    artifact = torch.load(out, map_location="cpu")
    assert "state_dict" in artifact
