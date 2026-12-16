"""Grid search and independent learning-curve fits."""

from itertools import product

import numpy as np

from common.data import create_folds
from preprocessing.preprocessing import Preprocessor


def grid_search_cross_validation(model_class, X, y, score, *, k=5):
    grid = product((0.005, 0.01, 0.05), (300, 800), (0.0, 0.01))
    folds = []
    for X_train, y_train, X_val, y_val in create_folds(X, y, k):
        prep = Preprocessor().fit(X_train)
        folds.append((prep.transform(X_train), y_train,
                      prep.transform(X_val), y_val))

    best_score = float("-inf")
    best_params = None
    for lr, steps, lmd in grid:
        params = dict(learning_rate=lr, n_steps=steps, lmd=lmd)
        scores = []
        for X_train, y_train, X_val, y_val in folds:
            model = model_class(n_features=X_train.shape[1], **params)
            try:
                model.fit_fullbatch(X_train, y_train, X_val, y_val)
                scores.append(score(model, X_val, y_val))
            except FloatingPointError:
                scores = [float("nan")]
                break
        mean_score = np.mean(scores)
        if np.isfinite(mean_score) and mean_score > best_score:
            best_score = mean_score
            best_params = params
    if best_params is None:
        raise ValueError("None of the parameter combinations produced a finite score.")
    return best_params, best_score


def learning_curves(model_class, X_train, y_train, X_val, y_val, params):
    sizes = np.unique(np.linspace(max(2, len(y_train) // 10),
                                  len(y_train), 8, dtype=int))
    train_losses, val_losses = [], []
    for size in sizes:
        # Refit both preprocessing and model for each training subset.
        prep = Preprocessor().fit(X_train.iloc[:size])
        Xt = prep.transform(X_train.iloc[:size])
        Xv = prep.transform(X_val)
        model = model_class(n_features=Xt.shape[1], **params)
        train, val, _ = model.fit_fullbatch(Xt, y_train[:size], Xv, y_val)
        train_losses.append(train[-1])
        val_losses.append(val[-1])
    return sizes, train_losses, val_losses
