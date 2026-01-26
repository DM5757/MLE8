# Iris MLP Training Report

## Introduction

This short report summarizes training of a small MLP classifier on the Iris dataset. The project includes reproducible data-prep (Wikipedia fetch with sklearn fallback), Dockerized training and inference, unit tests and reporting artifacts.

## Data & Processing

- Primary source: Wikipedia Iris table (script: `scripts/make_data.py`) with an offline fallback to scikit-learn.
- Committed CSVs: `datafiles/training.csv`, `datafiles/inference.csv`.
- Split strategy: `training.csv` is internally resplit into train/val/test (80/20 then 80/20 of train for val), stratified by class.
- Standardization: feature-wise mean/std fitted on the train split.

## Model & Training

- Model: small MLP with two hidden layers (32 units) and ReLU activations.
- Training: Adam optimizer, cross-entropy loss, CPU training (Iris is tiny).
- Hyperparameters saved under `reports/metrics.json`.

## Results

Key artifacts:

- `reports/metrics.json` — dataset sizes, hyperparams, best val acc, test acc, and per-class metrics (precision/recall/f1).
- `reports/confusion_matrix.png` — confusion matrix on the test split.
- `reports/learning_curve.png` — train loss + val accuracy per epoch.

- High test accuracy suggests the MLP separates Iris classes well.
- Confusion matrix highlights which classes get confused (e.g., versicolor vs virginica are more likely to be mixed).

## Conclusions

A compact MLP achieves strong performance on Iris with minimal compute. The repository provides reproducible training, inference, and reporting suitable for the homework rubric.
