"""Download (or regenerate) the Iris dataset and split into training/inference CSVs.

Primary source: Wikipedia table for the Iris flower dataset.
We *try* to fetch from Wikipedia to satisfy the requirement.
If your environment has no internet access, you can:
  1) run with --use-sklearn-fallback (uses scikit-learn built-in dataset), OR
  2) just use the already committed CSV files in datafiles/.

This script is intentionally written as a reproducible data-prep step.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Tuple

import pandas as pd


WIKI_URL = "https://en.wikipedia.org/wiki/Iris_flower_data_set"
EXPECTED_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def _fetch_from_wikipedia() -> pd.DataFrame:
    """Fetch Iris table from Wikipedia and return a clean dataframe."""
    logging.info("Fetching Iris dataset from Wikipedia: %s", WIKI_URL)
    # pandas.read_html parses HTML tables into dataframes
    tables = pd.read_html(WIKI_URL)
    # Wikipedia page has multiple tables; the actual iris data table usually has 150 rows.
    candidates = [t for t in tables if len(t) >= 150]
    if not candidates:
        raise RuntimeError("Could not find a 150-row Iris table on Wikipedia. Page format may have changed.")
    df = candidates[0].copy()

    # Normalize columns: Wikipedia tables can have slightly different column headers.
    # We'll try to map common variants to our canonical names.
    col_map = {}
    for c in df.columns:
        lc = str(c).lower()
        if "sepal" in lc and "length" in lc:
            col_map[c] = "sepal_length"
        elif "sepal" in lc and "width" in lc:
            col_map[c] = "sepal_width"
        elif "petal" in lc and "length" in lc:
            col_map[c] = "petal_length"
        elif "petal" in lc and "width" in lc:
            col_map[c] = "petal_width"
        elif "species" in lc or "class" in lc:
            col_map[c] = "species"
    df = df.rename(columns=col_map)

    missing = set(EXPECTED_COLS) - set(df.columns)
    if missing:
        raise RuntimeError(f"Wikipedia table is missing columns {missing}. Columns found: {list(df.columns)}")

    df = df[EXPECTED_COLS].copy()
    # Ensure numeric types
    for c in EXPECTED_COLS[:-1]:
        df[c] = pd.to_numeric(df[c], errors="raise")

    df["species"] = df["species"].astype(str).str.strip()
    return df


def _load_sklearn_fallback() -> pd.DataFrame:
    """Offline fallback: scikit-learn Iris dataset (same canonical features/classes)."""
    logging.warning("Using scikit-learn fallback dataset (offline mode).")

    from sklearn.datasets import load_iris  # local import to keep base deps minimal

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
            "target": "label",
        },
        inplace=True,
    )
    label_map = {i: iris.target_names[i] for i in range(len(iris.target_names))}
    df["species"] = df["label"].map(label_map)
    df = df[EXPECTED_COLS].copy()
    return df


def split_and_save(
    df: pd.DataFrame,
    out_dir: Path,
    inference_ratio: float = 0.2,
    random_state: int = 42,
) -> Tuple[Path, Path]:
    """Split dataset into training.csv and inference.csv."""
    if not 0.05 <= inference_ratio <= 0.5:
        raise ValueError("inference_ratio should be between 0.05 and 0.5 for this homework.")

    out_dir.mkdir(parents=True, exist_ok=True)

    from sklearn.model_selection import train_test_split

    train_df, inf_df = train_test_split(
        df,
        test_size=inference_ratio,
        random_state=random_state,
        stratify=df["species"],
    )

    train_path = out_dir / "training.csv"
    inf_path = out_dir / "inference.csv"

    train_df.to_csv(train_path, index=False)
    inf_df.to_csv(inf_path, index=False)

    logging.info("Saved training set: %s rows -> %s", len(train_df), train_path)
    logging.info("Saved inference set: %s rows -> %s", len(inf_df), inf_path)
    return train_path, inf_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="datafiles", help="Where to store CSV files")
    parser.add_argument("--inference-ratio", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--use-sklearn-fallback",
        action="store_true",
        help="Use scikit-learn Iris dataset if Wikipedia is unavailable.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    try:
        df = _fetch_from_wikipedia()
    except Exception as e:
        if args.use_sklearn_fallback:
            logging.exception("Wikipedia fetch failed; switching to fallback. Error: %s", e)
            df = _load_sklearn_fallback()
        else:
            raise RuntimeError(
                "Failed to download Iris dataset from Wikipedia. "
                "Re-run with --use-sklearn-fallback or ensure internet access."
            ) from e

    split_and_save(df, out_dir=out_dir, inference_ratio=args.inference_ratio, random_state=args.random_state)


if __name__ == "__main__":
    main()
