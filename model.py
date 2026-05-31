"""
CL09_T04 GitHub Actions ML pipeline entry point.

This file is used for Applied Project Task 2.
It uses the real Tetuan City Power Consumption dataset, trains a simple
regression model, and generates the required GitHub Actions artefacts:
- model_results.png
- metrics.txt
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


DATA_FILE = "Tetuan City power consumption.csv"
TARGET_COLUMN = "Zone 1 Power Consumption"


def main():
    print("Starting CL09_T04 GitHub Actions ML pipeline...")

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()

    print(f"Dataset loaded successfully. Shape: {df.shape}")
    print("Available columns:")
    print(df.columns.tolist())

    numeric_df = df.select_dtypes(include=[np.number])

    if TARGET_COLUMN not in numeric_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' was not found. "
            f"Available numeric columns are: {numeric_df.columns.tolist()}"
        )

    X = numeric_df.drop(columns=[TARGET_COLUMN])
    y = numeric_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=False
    )

    print("Training Random Forest regression model...")

    model = RandomForestRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    with open("metrics.txt", "w", encoding="utf-8") as f:
        f.write("CL09_T04 Tetuan City Power Consumption Forecasting\n")
        f.write("GitHub Actions Pipeline Results\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Dataset: {DATA_FILE}\n")
        f.write(f"Dataset shape: {df.shape}\n")
        f.write(f"Target variable: {TARGET_COLUMN}\n")
        f.write("Model: RandomForestRegressor\n\n")
        f.write(f"Mean Absolute Error MAE: {mae:.4f}\n")
        f.write(f"Root Mean Squared Error RMSE: {rmse:.4f}\n")

    plt.figure(figsize=(10, 5))
    plt.plot(y_test.values[:200], label="Actual")
    plt.plot(predictions[:200], label="Predicted")
    plt.title("Tetuan City Power Consumption Forecasting Results")
    plt.xlabel("Test Sample")
    plt.ylabel("Power Consumption")
    plt.legend()
    plt.tight_layout()
    plt.savefig("model_results.png", dpi=300)

    print("model_results.png and metrics.txt generated successfully.")
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
