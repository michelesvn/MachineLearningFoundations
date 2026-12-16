import numpy as np

from clustering.distances import as_matrix, euclidean_distances


class KMedoids:
    """Medoid swap search using the sum of Euclidean distances."""
    def __init__(self, n_clusters, max_iter=100, seed=42):
        if n_clusters < 1 or max_iter < 1:
            raise ValueError("Invalid clustering parameters.")
        self.n_clusters, self.max_iter, self.seed = n_clusters, max_iter, seed
        self.cluster_centers = None

    def fit(self, X):
        X = as_matrix(X)
        _, distinct = np.unique(X, axis=0, return_index=True)
        if self.n_clusters > len(distinct):
            raise ValueError("More clusters than distinct observations.")
        distances = euclidean_distances(X, X)
        rng = np.random.default_rng(self.seed)
        indices = list(rng.choice(distinct, self.n_clusters, replace=False))

        def cost(candidate):
            return float(distances[:, candidate].min(axis=1).sum())

        current = cost(indices)
        self.cost_history = [current]
        for _ in range(self.max_iter):
            best, best_cost = indices, current
            for k in range(self.n_clusters):
                for candidate in distinct:
                    if candidate in indices:
                        continue
                    proposal = indices.copy()
                    proposal[k] = candidate
                    value = cost(proposal)
                    if value < best_cost - 1e-10:
                        best, best_cost = proposal, value
            if best_cost >= current - 1e-10:
                break
            indices, current = best, best_cost
            self.cost_history.append(current)
        self.indices = np.array(indices)
        self.cluster_centers = X[self.indices].copy()
        return self

    def predict(self, X):
        if self.cluster_centers is None:
            raise ValueError("Fit the model first.")
        return euclidean_distances(X, self.cluster_centers).argmin(axis=1)

    def cost(self, X):
        return float(euclidean_distances(X, self.cluster_centers).min(axis=1).sum())
