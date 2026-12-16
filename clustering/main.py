"""Compare K-means and K-medoids on artificial two-dimensional clusters."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from clustering.distances import silhouette_score
from clustering.kmeans import KMeans
from clustering.kmedoids import KMedoids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Directory for plots")
    args = parser.parse_args()
    rng = np.random.default_rng(88)
    centers = np.array([[-5, -4], [-4, 5], [5, -3], [4, 5]])
    X = np.vstack([rng.normal(center, 1, (125, 2)) for center in centers])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    for name, model in (("K-means", KMeans(4)), ("K-medoids", KMedoids(4))):
        model.fit(X)
        labels = model.predict(X)
        print(f"{name}: silhouette={silhouette_score(X, labels):.4f}")
        if name == "K-means":
            print(f"  Inertia: {model.inertia(X):.4f}")
        else:
            print(f"  Total distance: {model.cost(X):.4f}")
        fig, ax = plt.subplots()
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=12)
        ax.scatter(*model.cluster_centers.T, marker="x", c="black", s=80)
        ax.set(title=name, xlabel="Feature 1 (standardized)", ylabel="Feature 2 (standardized)")
        fig.tight_layout()
        if args.output:
            path = Path(args.output)
            path.mkdir(parents=True, exist_ok=True)
            fig.savefig(path / f"{name.lower()}.png", dpi=150)
        else:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
