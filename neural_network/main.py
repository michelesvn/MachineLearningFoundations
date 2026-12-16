import argparse

import numpy as np

from common.data import load_data, split_data
from common.metrics import regression_metrics
from common.plots import plot_curves
from neural_network.neural_network import NeuralNetwork
from preprocessing.preprocessing import Preprocessor


def main():
    parser = argparse.ArgumentParser(description="Neural network regression exercise")
    parser.add_argument("--csv", help="Optional local insurance CSV")
    parser.add_argument("--output", help="Directory for plots (otherwise display them)")
    args = parser.parse_args()
    X, y = load_data("insurance_example.csv", "charges",
                     ["age", "sex", "bmi", "children", "smoker", "region"], args.csv)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)
    prep = Preprocessor().fit(X_train)
    Xt, Xv, Xte = map(prep.transform, (X_train, X_val, X_test))

    # Scaling the target helps gradient descent in the neural network.
    mean, std = np.mean(y_train), np.std(y_train)
    std = std if std > 0 else 1.0
    model = NeuralNetwork(layers=[Xt.shape[1], 12, 6, 1], learning_rate=0.05, n_steps=1500)
    train, val = model.fit(Xt, (y_train - mean) / std, Xv, (y_val - mean) / std)
    predictions = model.predict(Xte) * std + mean
    print("Neural network test metrics (original target scale):")
    for metric, value in regression_metrics(y_test, predictions).items():
        print(f"  {metric}: {value:.4f}")
    plot_curves(range(1, len(train) + 1), train, val,
                "Epoch", "Loss (scaled target)", "Neural network loss", args.output)


if __name__ == "__main__":
    main()
