"""Visualize the cost and gradient-descent path for a one-feature regression."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.data import load_data, split_data
from linear_regression.linear_regression import LinearRegression
from preprocessing.preprocessing import Preprocessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Optional local housing CSV")
    parser.add_argument("--output", help="Directory for plots")
    args = parser.parse_args()
    X, y = load_data("housing_example.csv", "SalePrice", ["GrLivArea"], args.csv)
    (X_train, y_train), (X_val, y_val), _ = split_data(X, y)
    prep = Preprocessor().fit(X_train)
    Xt, Xv = prep.transform(X_train), prep.transform(X_val)
    model = LinearRegression(n_features=1, n_steps=300, learning_rate=0.05)
    losses, _, history = model.fit_fullbatch(Xt, y_train, Xv, y_val)
    design = np.c_[np.ones(len(Xt)), Xt]
    initial_span = np.ptp(history, axis=0)
    padding = np.maximum(initial_span * 0.1, 1)
    axes = [np.linspace(history[:, i].min() - padding[i],
                        history[:, i].max() + padding[i], 60) for i in range(2)]
    intercept, slope = np.meshgrid(*axes)
    params = np.vstack([intercept.ravel(), slope.ravel()])
    cost = np.mean((design @ params - y_train[:, None]) ** 2, axis=0).reshape(intercept.shape) / 2
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(intercept, slope, cost, cmap="viridis", alpha=0.7)
    ax.plot(history[:, 0], history[:, 1], losses, color="red", label="Gradient descent")
    ax.set(xlabel="Intercept", ylabel="Slope", zlabel="Half MSE", title="Linear regression cost surface")
    ax.legend()
    fig.tight_layout()
    if args.output:
        path = Path(args.output)
        path.mkdir(parents=True, exist_ok=True)
        fig.savefig(path / "cost_surface.png", dpi=150)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
