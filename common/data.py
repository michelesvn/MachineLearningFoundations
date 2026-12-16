"""Small data-handling functions shared by the exercises."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "datasets"


def load_data(filename, target, features=None, csv_path=None):
    """Read the example CSV or a local dataset with the same columns."""
    path = Path(csv_path) if csv_path else DATA_DIR / filename
    data = pd.read_csv(path).drop_duplicates()
    data = data.dropna(subset=[target]).reset_index(drop=True)
    y = data.pop(target).to_numpy(dtype=float)
    X = data if features is None else data[features]
    return X, y


def split_data(X, y, seed=123):
    """Hold-out: 56% training, 24% validation and 20% test (approximately)."""
    if len(X) != len(y) or len(y) < 5:
        raise ValueError("At least five matching observations are required.")
    indices = np.random.default_rng(seed).permutation(len(y))
    development_end = round(len(y) * 0.8)
    train_end = round(development_end * 0.7)
    groups = (indices[:train_end], indices[train_end:development_end],
              indices[development_end:])
    return tuple((X.iloc[idx].reset_index(drop=True), y[idx]) for idx in groups)


def create_folds(X, y, k=5, seed=123):
    """Each observation is in exactly one validation fold."""
    if len(X) != len(y) or not 2 <= k <= len(y):
        raise ValueError("Invalid number of folds or mismatched dataset lengths.")
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), k)
    for i, val in enumerate(folds):
        train = np.concatenate([fold for j, fold in enumerate(folds) if i != j])
        yield X.iloc[train], y[train], X.iloc[val], y[val]


def batches(n_samples, batch_size, rng):
    """Shuffle observations at each epoch, including the final partial batch."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    order = rng.permutation(n_samples)
    for start in range(0, n_samples, batch_size):
        yield order[start:start + batch_size]
