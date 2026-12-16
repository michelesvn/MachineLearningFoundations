import numpy as np

from common.gradient_descent import design_matrix, fit_batches
from common.metrics import classification_metrics, confusion_matrix


class LogisticRegression:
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

    @staticmethod
    def sigmoid(Z):
        # Equivalent to 1 / (1 + exp(-Z)), without exponential overflow.
        return np.exp(-np.logaddexp(0, -Z))

    def gradient(self, X, y):
        error = self.sigmoid(X @ self.theta) - y
        gradient = X.T @ error / len(y)
        gradient[1:] += self.lmd * self.theta[1:]
        return gradient

    def loss(self, X, y):
        Z = X @ self.theta
        # Binary cross-entropy calculated directly from logits.
        data_loss = np.mean(np.logaddexp(0, Z) - y * Z)
        return data_loss + self.lmd * np.sum(self.theta[1:] ** 2) / 2

    def _fit(self, X_train, y_train, X_val, y_val, batch_size):
        if not np.isin(y_train, [0, 1]).all() or not np.isin(y_val, [0, 1]).all():
            raise ValueError("Logistic regression requires binary labels (0 or 1).")
        return fit_batches(self, X_train, y_train, X_val, y_val, batch_size)

    def fit_fullbatch(self, X_train, y_train, X_val, y_val):
        return self._fit(X_train, y_train, X_val, y_val, len(X_train))

    def fit_stoch(self, X_train, y_train, X_val, y_val):
        return self._fit(X_train, y_train, X_val, y_val, 1)

    def fit_minibatch(self, X_train, y_train, X_val, y_val, bsize=32):
        return self._fit(X_train, y_train, X_val, y_val, bsize)

    def predict_proba(self, X_test):
        if self.theta is None:
            raise ValueError("Fit the model before predicting.")
        return self.sigmoid(design_matrix(X_test) @ self.theta)

    def predict(self, X_test, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one.")
        return (self.predict_proba(X_test) >= threshold).astype(int)

    def confusion_matrix(self, X_test, y_test):
        return confusion_matrix(y_test, self.predict(X_test))

    def compute_performance(self, X_test, y_test):
        return classification_metrics(y_test, self.predict(X_test))
