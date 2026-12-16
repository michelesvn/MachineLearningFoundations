import numpy as np


def as_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not all(X.shape) or not np.isfinite(X).all():
        raise ValueError("Expected a non-empty, finite matrix.")
    return X


def euclidean_distances(X, centers):
    X, centers = as_matrix(X), as_matrix(centers)
    if X.shape[1] != centers.shape[1]:
        raise ValueError("Feature dimensions differ.")
    return np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)


def silhouette_score(X, labels):
    """Mean silhouette coefficient; singleton clusters have score zero."""
    X = as_matrix(X)
    labels = np.asarray(labels)
    if labels.shape != (len(X),):
        raise ValueError("One label per observation is required.")
    groups = np.unique(labels)
    if not 2 <= len(groups) < len(X):
        raise ValueError("Silhouette requires 2 to n-1 nonempty clusters.")
    D = euclidean_distances(X, X)
    scores = []
    for i, label in enumerate(labels):
        own = labels == label
        if own.sum() == 1:
            scores.append(0.0)
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == g].mean() for g in groups if g != label)
        scores.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return float(np.mean(scores))
