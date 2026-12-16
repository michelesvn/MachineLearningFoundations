import numpy as np

from clustering.distances import as_matrix, euclidean_distances


class KMeans:
    """Lloyd's algorithm: assign to the nearest centroid and recompute means."""
    def __init__(self, n_clusters, max_iter=100, tol=1e-6, seed=42):
        if n_clusters < 1 or max_iter < 1 or tol < 0:
            raise ValueError("Invalid clustering parameters.")
        self.n_clusters, self.max_iter, self.tol = n_clusters, max_iter, tol
        self.seed = seed
        self.cluster_centers = None

    def fit(self, X):
        X = as_matrix(X)
        unique = np.unique(X, axis=0)
        if self.n_clusters > len(unique):
            raise ValueError("More clusters than distinct observations.")
        rng = np.random.default_rng(self.seed)
        self.cluster_centers = unique[rng.choice(len(unique), self.n_clusters, replace=False)]
        self.inertia_history = []
        for _ in range(self.max_iter):
            distances = euclidean_distances(X, self.cluster_centers)
            labels = distances.argmin(axis=1)
            new = self.cluster_centers.copy()
            active, empty = [], []
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members):
                    new[k] = members.mean(axis=0)
                    active.append(k)
                else:
                    empty.append(k)
            # Re-seed empty clusters one at a time to avoid choosing the same point.
            for k in empty:
                remaining = euclidean_distances(X, new[active]).min(axis=1)
                new[k] = X[np.argmax(remaining)]
                active.append(k)
            shift = np.linalg.norm(new - self.cluster_centers)
            self.cluster_centers = new
            self.inertia_history.append(self.inertia(X))
            if shift <= self.tol:
                break
        return self

    def predict(self, X):
        if self.cluster_centers is None:
            raise ValueError("Fit the model first.")
        return euclidean_distances(X, self.cluster_centers).argmin(axis=1)

    def inertia(self, X):
        return float(np.sum(euclidean_distances(X, self.cluster_centers).min(axis=1) ** 2))
