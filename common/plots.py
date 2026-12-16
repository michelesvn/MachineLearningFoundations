"""Learning curves and training/validation loss plots."""

from pathlib import Path

import matplotlib.pyplot as plt


def plot_curves(x, train, validation, xlabel, ylabel, name, output_dir=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, train, label="Training")
    ax.plot(x, validation, label="Validation")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=name)
    ax.legend()
    fig.tight_layout()
    if output_dir:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        fig.savefig(path / (name.lower().replace(" ", "_") + ".png"), dpi=150)
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)


def plot_roc(y, probabilities, name, output_dir=None):
    from common.metrics import roc_curve

    fpr, tpr, auc = roc_curve(y, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=name,
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    if output_dir:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        fig.savefig(path / (name.lower().replace(" ", "_") + ".png"), dpi=150)
    else:
        plt.show()
    plt.close(fig)
    return auc
