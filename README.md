# MachineLearningFoundations

Python coursework on data preprocessing, regression, classification, neural networks, and clustering.

## Overview

A collection of exercises based on the Foundations of Machine Learning course. The focus is on understanding the algorithms and their training procedures through direct implementations in NumPy, rather than relying on pre-built machine learning models.

## Exercises

| Exercise | Topics |
| --- | --- |
| [Preprocessing](preprocessing/) | Missing values, duplicate removal, categorical encoding, IQR-based outlier detection, Z-score normalization |
| [Linear regression](linear_regression/) | Multiple linear regression, gradient descent, L2 regularization, regression metrics |
| [Logistic regression](logistic_regression/) | Binary classification, sigmoid function, cross-entropy, confusion matrix, classification metrics |
| [Neural network](neural_network/) | Feed-forward regression and binary classification, linear or sigmoid output, backpropagation |
| [Clustering](clustering/) | K-means, K-medoids, Euclidean distances, silhouette coefficient |

Both linear and logistic regression include full-batch, stochastic and mini-batch gradient descent. The main scripts compare a fixed set of hyperparameters with a grid search using five-fold cross-validation. They also plot training and validation losses and learning curves. A separate one-feature regression exercise visualizes the cost surface and gradient-descent trajectory.

## Experimental Workflow

```text
Dataset
   |
   +-- Training ----> Cross-validation / model fitting
   |
   +-- Validation -> Loss and learning curves
   |
   +-- Test -------> Final evaluation
```

Preprocessing parameters are estimated on the training data (or the training fold during cross-validation). The validation and test partitions are transformed using the same parameters.

The regression exercises report MAE, MSE, RMSE and R²; the linear model also reports MAPE and MPE on nonzero targets. The classification exercises report accuracy, precision, recall, false positive rate, confusion matrices and ROC/AUC. The regression neural network normalizes the training target and converts predictions back to the original scale. For binary classification, the same network uses sigmoid output and binary cross-entropy.

Clustering is an unsupervised exercise: both models are fitted to the same standardized synthetic observations. K-means optimizes squared distances to centroids; K-medoids minimizes distances to selected observations. Silhouette evaluates cluster separation without using labels. The exercise is exploratory, not a held-out predictive benchmark.

## Technologies

| Technology | Purpose |
| --- | --- |
| Python | Implementation of the exercises |
| NumPy | Numerical operations and model training |
| pandas | Tabular data processing |
| Matplotlib | Loss, learning curves, ROC, cost surface and cluster visualization |

## Project Structure

```text
MachineLearningFoundations/
├── common/                 # Shared data, optimization, metrics and plotting functions
├── datasets/               # Synthetic example CSVs and generation script
├── preprocessing/          # Data preprocessing exercise
├── linear_regression/      # Linear regression model and experiment
├── logistic_regression/    # Logistic regression model and experiment
├── neural_network/         # Shared network, regression and classification
├── clustering/             # K-means, K-medoids and evaluation
├── tests/                  # Numerical and functional checks
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or later is required. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Usage

Run each exercise from the repository directory:

```bash
python -m preprocessing.main
python -m linear_regression.main
python -m logistic_regression.main
python -m neural_network.main
python -m neural_network.classification
python -m clustering.main
python -m linear_regression.cost_surface
```

The example datasets are included. The training scripts display plots by default; use `--output` to save them instead:

```bash
python -m linear_regression.main --output outputs/linear_regression
```

For the supervised exercises, a compatible local dataset can be supplied using `--csv path/to/file.csv`. The clustering example generates synthetic data in the script. See [datasets/README.md](datasets/README.md) for the expected data format and the origin of the examples.

To run the checks:

```bash
python -m unittest discover -s tests -v
```

## Academic Context

Based on personal exercises from the Foundations of Machine Learning course, part of the MSc in Computer Engineering (Artificial Intelligence and Data Science) at Politecnico di Bari.

The different versions of the personal coursework have been consolidated for independent use. The original regression and classification neural networks share a corrected implementation, and the clustering and optimization exercises have been revised for reproducibility. Example datasets, executable scripts and numerical checks were added or updated during repository preparation. This is a coursework collection, not an official course distribution or a production-ready machine learning library.

## License

No open-source license is specified. The repository excludes shared course handouts and the original datasets; any applicable third-party rights remain unaffected.
