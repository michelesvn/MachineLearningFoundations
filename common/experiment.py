"""Hold-out and grid-search comparison used in the regression exercises."""

from common.data import split_data
from common.optimization import grid_search_cross_validation, learning_curves
from common.plots import plot_curves, plot_roc
from common.metrics import percentage_errors
from preprocessing.preprocessing import Preprocessor


def compare_models(model_class, X, y, score_key, output=None):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)

    def score(model, X_val, y_val):
        return model.compute_performance(X_val, y_val)[score_key]

    # Only the training partition is used for model selection.
    best_params, best_score = grid_search_cross_validation(model_class, X_train,
                                                            y_train, score)
    print(f"Best CV {score_key}: {best_score:.4f}")
    print("Selected parameters:", best_params)

    prep = Preprocessor().fit(X_train)
    Xt, Xv, Xte = map(prep.transform, (X_train, X_val, X_test))
    baseline = dict(learning_rate=0.01, n_steps=800, lmd=0.0)

    for name, params in (("Holdout", baseline), ("Grid search", best_params)):
        model = model_class(n_features=Xt.shape[1], **params)
        train, val, _ = model.fit_fullbatch(Xt, y_train, Xv, y_val)
        results = model.compute_performance(Xte, y_test)
        print(f"{name} test metrics:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
        if score_key == "r2":
            for k, v in percentage_errors(y_test, model.predict(Xte)).items():
                print(f"  {k}: {v:.4f}%")
        if hasattr(model, "confusion_matrix"):
            print("  Confusion matrix:", model.confusion_matrix(Xte, y_test))
            if len(set(y_test)) == 2:
                auc = plot_roc(y_test, model.predict_proba(Xte), name + " ROC", output)
                print(f"  ROC AUC: {auc:.4f}")
        plot_curves(range(1, len(train) + 1), train, val,
                    "Epoch", "Loss", name + " loss", output)
        sizes, train, val = learning_curves(model_class, X_train, y_train,
                                             X_val, y_val, params)
        plot_curves(sizes, train, val, "Training examples", "Loss",
                    name + " learning curve", output)
