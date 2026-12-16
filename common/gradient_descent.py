"""Gradient descent shared by the two regression models."""

import numpy as np

from common.data import batches


def design_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    return np.c_[np.ones(len(X)), X]  # Intercept column


def fit_batches(model, X_train, y_train, X_val, y_val, batch_size):
    X_train, X_val = design_matrix(X_train), design_matrix(X_val)
    y_train = np.asarray(y_train, dtype=float).ravel()
    y_val = np.asarray(y_val, dtype=float).ravel()
    m = len(y_train)
    if not m or not len(y_val) or len(X_train) != m or len(X_val) != len(y_val):
        raise ValueError("Empty or mismatched training/validation data.")
    if X_train.shape[1] != model.n_features + 1 or X_val.shape[1] != X_train.shape[1]:
        raise ValueError("Unexpected number of features.")
    if not all(np.isfinite(a).all() for a in (X_train, X_val, y_train, y_val)):
        raise ValueError("Training and validation data must be finite.")

    rng = np.random.default_rng(model.seed)
    model.theta = rng.normal(0, 0.01, model.n_features + 1)
    cost_history = np.zeros(model.n_steps)
    cost_history_val = np.zeros(model.n_steps)
    theta_history = np.zeros((model.n_steps, model.n_features + 1))

    for step in range(model.n_steps):
        for idx in batches(m, batch_size, rng):
            gradient = model.gradient(X_train[idx], y_train[idx])
            model.theta -= model.learning_rate * gradient
        # Both losses use the same parameters, after the complete epoch.
        cost_history[step] = model.loss(X_train, y_train)
        cost_history_val[step] = model.loss(X_val, y_val)
        theta_history[step] = model.theta
        if not np.isfinite(cost_history[step]) or not np.isfinite(cost_history_val[step]):
            raise FloatingPointError("Gradient descent diverged; reduce the learning rate.")

    return cost_history, cost_history_val, theta_history
