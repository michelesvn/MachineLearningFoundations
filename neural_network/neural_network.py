import numpy as np


class NeuralNetwork:
    """Feed-forward network for regression or binary classification."""
    def __init__(self, layers, learning_rate=0.03, n_steps=1000, lmd=0.0, seed=123, task="regression"):
        if len(layers) < 2 or layers[-1] != 1 or min(layers) < 1:
            raise ValueError("Provide positive layer sizes and one output neuron.")
        if learning_rate <= 0 or n_steps < 1 or lmd < 0:
            raise ValueError("Invalid training parameters.")
        if task not in ("regression", "classification"):
            raise ValueError("Invalid task.")
        self.task = task
        self.layers = layers
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.lmd = lmd
        self.seed = seed
        self.w, self.b = {}, {}

    @staticmethod
    def sigmoid(Z):
        return np.exp(-np.logaddexp(0, -Z))

    @staticmethod
    def sigmoid_derivative(A):
        return A * (1 - A)

    def init_parameters(self):
        rng = np.random.default_rng(self.seed)
        for l in range(1, len(self.layers)):
            scale = np.sqrt(2 / (self.layers[l - 1] + self.layers[l]))
            self.w[l] = rng.normal(0, scale, (self.layers[l], self.layers[l - 1]))
            self.b[l] = np.zeros((self.layers[l], 1))

    def forward_propagation(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.layers[0] or not np.isfinite(X).all():
            raise ValueError("Expected a finite two-dimensional feature matrix.")
        values = {"A0": X.T}
        last = len(self.layers) - 1
        for l in range(1, last + 1):
            Z = self.w[l] @ values[f"A{l-1}"] + self.b[l]
            values[f"Z{l}"] = Z
            # Only regression uses a linear output layer.
            values[f"A{l}"] = Z if l == last and self.task == "regression" else self.sigmoid(Z)
        return values

    def compute_cost(self, values, y):
        last = len(self.layers) - 1
        y = np.asarray(y).ravel()
        if self.task == "classification":
            logits = values[f"Z{last}"].ravel()
            loss = np.mean(np.logaddexp(0, logits) - y * logits)
        else:
            loss = np.mean((values[f"A{last}"].ravel() - y) ** 2) / 2
        penalty = sum(np.sum(w ** 2) for w in self.w.values())
        return loss + self.lmd * penalty / 2

    def backward_propagation(self, values, y):
        # Both output/loss pairs yield dZ = prediction - target.
        last = len(self.layers) - 1
        dZ = values[f"A{last}"] - np.asarray(y).reshape(1, -1)
        dw, db = {}, {}
        for l in range(last, 0, -1):
            A_prev = values[f"A{l-1}"]
            dw[l] = dZ @ A_prev.T / len(y) + self.lmd * self.w[l]
            db[l] = np.mean(dZ, axis=1, keepdims=True)
            if l > 1:
                dZ = (self.w[l].T @ dZ) * self.sigmoid_derivative(A_prev)
        return dw, db

    def fit(self, X_train, y_train, X_val, y_val):
        X_train, X_val = np.asarray(X_train), np.asarray(X_val)
        y_train, y_val = np.asarray(y_train).ravel(), np.asarray(y_val).ravel()
        if (X_train.ndim != 2 or X_val.ndim != 2
                or X_train.shape != (len(y_train), self.layers[0])
                or X_val.shape != (len(y_val), self.layers[0])
                or not len(y_train) or not len(y_val)):
            raise ValueError("Unexpected feature or target dimensions.")
        if not all(np.isfinite(a).all() for a in (X_train, X_val, y_train, y_val)):
            raise ValueError("Training and validation data must be finite.")
        if self.task == "classification" and not all(np.isin(y, [0, 1]).all() for y in (y_train, y_val)):
            raise ValueError("Classification targets must be binary.")
        self.init_parameters()
        train_loss, val_loss = [], []
        for _ in range(self.n_steps):
            values = self.forward_propagation(X_train)
            dw, db = self.backward_propagation(values, y_train)
            for l in self.w:
                self.w[l] -= self.learning_rate * dw[l]
                self.b[l] -= self.learning_rate * db[l]
            train_loss.append(self.compute_cost(self.forward_propagation(X_train), y_train))
            val_loss.append(self.compute_cost(self.forward_propagation(X_val), y_val))
            if not np.isfinite(train_loss[-1]) or not np.isfinite(val_loss[-1]):
                raise FloatingPointError("Training diverged.")
        return np.array(train_loss), np.array(val_loss)

    def _output(self, X):
        if not self.w:
            raise ValueError("Fit the network before predicting.")
        return self.forward_propagation(X)[f"A{len(self.layers)-1}"].ravel()


    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("Probabilities are only available for classification.")
        return self._output(X)

    def predict(self, X, threshold=0.5):
        values = self._output(X)
        if self.task == "regression":
            return values
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one.")
        return (values >= threshold).astype(int)
