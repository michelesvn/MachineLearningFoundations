"""Missing values, categorical encoding, IQR and Z-score normalization."""

import numpy as np
import pandas as pd


class Preprocessor:
    def fit(self, X):
        # Estimate all preprocessing parameters from the training set only.
        X = X.replace([np.inf, -np.inf], np.nan)
        self.columns = list(X.columns)
        self.numeric = list(X.select_dtypes(include="number").columns)
        self.categorical = [c for c in self.columns if c not in self.numeric]
        numeric = X[self.numeric].astype(float)
        self.means = numeric.mean().fillna(0.0)
        self.scales = numeric.fillna(self.means).std(ddof=0).replace(0, 1).fillna(1)
        self.modes = {}
        self.categories = {}
        for col in self.categorical:
            mode = X[col].mode()
            self.modes[col] = mode.iloc[0] if not mode.empty else "missing"
            values = X[col].astype(object).fillna(self.modes[col]).astype(str)
            self.categories[col] = sorted(values.unique())
        return self

    def transform(self, X):
        X = X[self.columns].replace([np.inf, -np.inf], np.nan)
        numeric = X[self.numeric].astype(float).fillna(self.means)
        numeric = (numeric - self.means) / self.scales
        parts = [numeric.to_numpy(dtype=float)]
        # Keep the same columns and ordering for every data split.
        for col in self.categorical:
            values = X[col].astype(object).fillna(self.modes[col]).astype(str)
            levels = self.categories[col]
            # Binary categories need one indicator; others use one-hot encoding.
            if len(levels) == 2:
                levels = levels[1:]
            for category in levels:
                parts.append((values == category).to_numpy(dtype=float)[:, None])
        return np.concatenate(parts, axis=1)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def outlier_mask(X, multiplier=1.5, min_features=3):
    """Flag training rows outside IQR bounds in at least min_features columns."""
    if multiplier < 0 or min_features < 1:
        raise ValueError("Invalid IQR parameters.")
    numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    # Ignore binary indicators, identifiers (excluded by caller) and constants.
    numeric = numeric.loc[:, numeric.nunique() > 2]
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    numeric = numeric.loc[:, iqr > 0]
    lower = (q1 - multiplier * iqr).reindex(numeric.columns)
    upper = (q3 + multiplier * iqr).reindex(numeric.columns)
    flags = (numeric.lt(lower) | numeric.gt(upper)).sum(axis=1)
    return (flags >= min_features).to_numpy()
