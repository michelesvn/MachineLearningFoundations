import argparse

from common.data import load_data, split_data
from preprocessing.preprocessing import Preprocessor, outlier_mask


def main():
    parser = argparse.ArgumentParser(description="Housing data preprocessing exercise")
    parser.add_argument("--csv", help="Optional local housing CSV")
    args = parser.parse_args()
    X, y = load_data("housing_example.csv", "SalePrice", csv_path=args.csv)
    X = X.drop(columns=["Id"], errors="ignore")
    print("Original data:", X.shape)
    print("Missing values:")
    print(X.isna().sum())

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X, y)
    # Drop sparse features using the training partition only.
    sparse = X_train.columns[X_train.isna().mean() > 0.5]
    if len(sparse):
        print("Sparse features removed:", ", ".join(sparse))
    X_train, X_val, X_test = (frame.drop(columns=sparse)
                              for frame in (X_train, X_val, X_test))
    # Optional IQR filtering is applied only to training observations.
    keep = ~outlier_mask(X_train)
    print("Training outliers removed:", int((~keep).sum()))
    if not keep.any():
        raise ValueError("IQR filtering removed every training observation.")
    X_train, y_train = X_train.loc[keep], y_train[keep]
    prep = Preprocessor().fit(X_train)

    for name, features, target in (("Train", X_train, y_train),
                                    ("Validation", X_val, y_val),
                                    ("Test", X_test, y_test)):
        transformed = prep.transform(features)
        print(f"{name}: X {transformed.shape}, y {target.shape}")


if __name__ == "__main__":
    main()
