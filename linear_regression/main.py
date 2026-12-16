import argparse

from common.data import load_data
from common.experiment import compare_models
from linear_regression.linear_regression import LinearRegression


def main():
    parser = argparse.ArgumentParser(description="House price regression exercise")
    parser.add_argument("--csv", help="Optional local housing CSV")
    parser.add_argument("--output", help="Directory for plots (otherwise display them)")
    args = parser.parse_args()
    X, y = load_data("housing_example.csv", "SalePrice",
                     ["GrLivArea", "LotArea", "GarageArea", "FullBath"], args.csv)
    compare_models(LinearRegression, X, y, "r2", args.output)


if __name__ == "__main__":
    main()
