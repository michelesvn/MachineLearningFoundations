import numpy as np

from common.gradient_descent import design_matrix, fit_batches
from common.metrics import regression_metrics


class LinearRegression:
    def __init__(self, learning_rate=1e-2, n_steps=2000, n_features=1,
                 lmd=0.0, seed=123):
        if learning_rate <= 0 or n_steps < 1 or n_features < 1 or lmd < 0:
            raise ValueError("Invalid training parameters.")
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.n_features = n_features
        self.lmd = lmd
        self.seed = seed
        self.theta = None

    def gradient(self, X, y):
        error = X @ self.theta - y
        gradient = X.T @ error / len(y)
        gradient[1:] += self.lmd * self.theta[1:]
        return gradient

    def loss(self, X, y):
        error = X @ self.theta - y
        # Half mean squared error plus L2 penalty (excluding the intercept).
        return np.mean(error ** 2) / 2 + self.lmd * np.sum(self.theta[1:] ** 2) / 2

    def fit_fullbatch(self, X_train, y_train, X_val, y_val):
        return fit_batches(self, X_train, y_train, X_val, y_val, len(X_train))

    def fit_stoch(self, X_train, y_train, X_val, y_val):
        return fit_batches(self, X_train, y_train, X_val, y_val, 1)

    def fit_minibatch(self, X_train, y_train, X_val, y_val, bsize=32):
        return fit_batches(self, X_train, y_train, X_val, y_val, bsize)

    def predict(self, X_test):
        if self.theta is None:
            raise ValueError("Fit the model before predicting.")
        return design_matrix(X_test) @ self.theta

    def compute_performance(self, X_test, y_test):
        return regression_metrics(y_test, self.predict(X_test))
