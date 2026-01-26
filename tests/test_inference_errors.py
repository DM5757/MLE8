from pathlib import Path
import pytest

from inference.run_inference import load_artifact

def test_inference_raises_without_model(tmp_path):
    missing = tmp_path / "no_model.pt"
    with pytest.raises(FileNotFoundError):
        load_artifact(missing)
