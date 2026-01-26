from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

def test_training_and_inference_csv_exist():
    train_path = REPO_ROOT / "datafiles" / "training.csv"
    inf_path = REPO_ROOT / "datafiles" / "inference.csv"
    assert train_path.exists(), "training.csv is missing"
    assert inf_path.exists(), "inference.csv is missing"

def test_csv_columns():
    train_path = REPO_ROOT / "datafiles" / "training.csv"
    df = pd.read_csv(train_path)
    expected = {"sepal_length", "sepal_width", "petal_length", "petal_width", "species"}
    assert expected.issubset(df.columns), f"Missing columns: {expected - set(df.columns)}"
    assert len(df) > 0
