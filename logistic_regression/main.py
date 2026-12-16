import argparse

from common.data import load_data
from common.experiment import compare_models
from logistic_regression.logistic_regression import LogisticRegression


def main():
    parser = argparse.ArgumentParser(description="Binary classification exercise")
    parser.add_argument("--csv", help="Optional local diabetes-format CSV")
    parser.add_argument("--output", help="Directory for plots (otherwise display them)")
    args = parser.parse_args()
    features = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
    X, y = load_data("classification_example.csv", "Outcome", features, args.csv)
    if args.csv:
        # In the original diabetes-format dataset, zeros can indicate missing
        # measurements in these columns. A zero pregnancy count is valid.
        measurements = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        X = X.copy()
        X[measurements] = X[measurements].replace(0, float("nan"))
    compare_models(LogisticRegression, X, y, "accuracy", args.output)


if __name__ == "__main__":
    main()
