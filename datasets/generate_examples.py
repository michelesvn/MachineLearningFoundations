"""Generate fictional tabular data for running the exercises without external files."""

from pathlib import Path

import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(123)
    folder = Path(__file__).resolve().parent
    n = 400

    area = rng.integers(700, 3000, n)
    lot = rng.integers(2500, 17000, n)
    garage = rng.integers(0, 900, n)
    baths = rng.integers(1, 4, n)
    frontage = rng.normal(70, 18, n)
    frontage[::17] = np.nan
    houses = pd.DataFrame({
        "GrLivArea": area, "LotArea": lot, "GarageArea": garage, "FullBath": baths,
        "LotFrontage": frontage.round(1),
        "Neighborhood": rng.choice(["A", "B", "C"], n),
        "SalePrice": (35000 + 70 * area + 2 * lot + 22 * garage + 8000 * baths
                      + rng.normal(0, 16000, n)).round(2),
    })
    houses.to_csv(folder / "housing_example.csv", index=False)

    age = rng.integers(20, 75, n)
    glucose = rng.normal(115, 25, n).clip(60, 220)
    bmi = rng.normal(29, 6, n).clip(16, 50)
    # Arbitrary classification signal; not a medical model or a population sample.
    logit = (glucose - 115) / 25 + (bmi - 29) / 6 + (age - 45) / 25
    labels = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    classification = pd.DataFrame({
        "Pregnancies": rng.integers(0, 10, n),
        "Glucose": glucose.round(1),
        "BloodPressure": rng.normal(75, 12, n).clip(45, 125).round(1),
        "SkinThickness": rng.integers(10, 50, n),
        "Insulin": rng.integers(30, 240, n),
        "BMI": bmi.round(1),
        "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, n).round(3),
        "Age": age,
        "Outcome": labels,
    })
    classification.to_csv(folder / "classification_example.csv", index=False)

    age = rng.integers(18, 65, n)
    bmi = rng.normal(30, 5, n).clip(17, 47)
    smoker = rng.choice(["yes", "no"], n, p=[0.25, 0.75])
    children = rng.integers(0, 5, n)
    insurance = pd.DataFrame({
        "age": age, "sex": rng.choice(["female", "male"], n),
        "bmi": bmi.round(1), "children": children, "smoker": smoker,
        "region": rng.choice(["northeast", "northwest", "southeast", "southwest"], n),
        "charges": (1000 + 130 * age + 50 * bmi + 350 * children
                    + (smoker == "yes") * (9000 + 200 * bmi)
                    + rng.normal(0, 900, n)).round(2),
    })
    insurance.to_csv(folder / "insurance_example.csv", index=False)


if __name__ == "__main__":
    main()
