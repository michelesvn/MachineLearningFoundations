"""Binary classification using the same feed-forward network."""

import argparse

import numpy as np
import pandas as pd

from common.data import DATA_DIR, split_data
from common.metrics import classification_metrics, confusion_matrix
from common.plots import plot_curves, plot_roc
from neural_network.neural_network import NeuralNetwork
from preprocessing.preprocessing import Preprocessor


def load_example(csv_path=None):
    data = pd.read_csv(csv_path or DATA_DIR / "classification_example.csv")
    if "diagnosis" in data:
        # Compatible with the cancer-format CSV used in the original exercise.
        data = data.dropna(subset=["diagnosis"])
        labels = data.pop("diagnosis")
        if not labels.isin(["M", "B"]).all():
            raise ValueError("Expected M/B diagnosis labels.")
        y = (labels == "M").to_numpy(dtype=int)
        X = data.drop(columns=["id"], errors="ignore")
        X = X.loc[:, ~X.columns.str.startswith("Unnamed:")]
    else:
        data = data.dropna(subset=["Outcome"])
        y = data.pop("Outcome").to_numpy(dtype=float)
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Expected binary Outcome labels.")
        y = y.astype(int)
        X = data
    # Remove identical feature/label rows before partitioning.
    keep = ~X.assign(_target=y).duplicated()
    return X.loc[keep].reset_index(drop=True), y[keep.to_numpy()]


def main():
    parser = argparse.ArgumentParser(description="Feed-forward binary classification exercise")
    parser.add_argument("--csv", help="Optional compatible classification CSV")
    parser.add_argument("--output", help="Directory for plots")
    args = parser.parse_args()
    X, y = load_example(args.csv)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)
    prep = Preprocessor().fit(X_train)
    Xt, Xv, Xte = map(prep.transform, (X_train, X_val, X_test))
    network = NeuralNetwork([Xt.shape[1], 12, 6, 1], task="classification",
                            learning_rate=0.1, n_steps=3000, lmd=0.001)
    train, val = network.fit(Xt, y_train, Xv, y_val)
    pred = network.predict(Xte)
    for name, value in classification_metrics(y_test, pred).items():
        print(f"{name}: {value:.4f}")
    print("Confusion matrix:", confusion_matrix(y_test, pred))
    if len(set(y_test)) == 2:
        auc = plot_roc(y_test, network.predict_proba(Xte), "Neural network ROC", args.output)
        print(f"ROC AUC: {auc:.4f}")
    plot_curves(np.arange(1, len(train) + 1), train, val, "Epoch",
                "Binary cross-entropy + L2", "Neural network classification loss", args.output)


if __name__ == "__main__":
    main()
