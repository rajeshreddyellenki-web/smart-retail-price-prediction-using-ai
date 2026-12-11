"""Trains two models, keeps the more accurate one and saves it to model.pkl"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save the chart to a file without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from generate_data import DATA_FILE, generate

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model.pkl"
CHART_FILE = BASE_DIR / "actual_vs_predicted.png"

TEXT_COLS = ["category", "season"]
NUMBER_COLS = ["cost_price", "competitor_price", "demand", "stock", "rating"]
TARGET = "selling_price"


def train():
    if not DATA_FILE.exists():
        generate()
    df = pd.read_csv(DATA_FILE)

    X, y = df[TEXT_COLS + NUMBER_COLS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    best = None
    for name, model in models.items():
        pipeline = Pipeline([
            ("prepare", ColumnTransformer(
                [("text", OneHotEncoder(handle_unknown="ignore"), TEXT_COLS)],
                remainder="passthrough")),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predicted)
        rmse = mean_squared_error(y_test, predicted) ** 0.5
        r2 = r2_score(y_test, predicted)
        print(f"{name:18s} MAE: {mae:8.2f}  RMSE: {rmse:8.2f}  R2: {r2:.4f}")

        if best is None or r2 > best["r2"]:
            best = {"name": name, "pipeline": pipeline, "r2": r2,
                    "mae": mae, "predicted": predicted}

    joblib.dump({"name": best["name"], "pipeline": best["pipeline"],
                 "r2": best["r2"], "mae": best["mae"]}, MODEL_FILE)

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, best["predicted"], s=12, alpha=0.6)
    limits = [0, max(y_test.max(), best["predicted"].max())]
    plt.plot(limits, limits, "r--", label="Perfect prediction")
    plt.xlabel("Actual price (Rs.)")
    plt.ylabel("Predicted price (Rs.)")
    plt.title(f"Actual vs Predicted Price ({best['name']})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHART_FILE, dpi=120)
    plt.close()

    print(f"\nBest model: {best['name']} (saved to {MODEL_FILE.name})")


if __name__ == "__main__":
    train()
