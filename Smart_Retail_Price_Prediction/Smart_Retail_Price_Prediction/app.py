"""Web application: run this file and open http://127.0.0.1:5000"""
import math

import joblib
import pandas as pd
from flask import Flask, render_template, request

from generate_data import CATEGORIES, SEASONS
from train_model import MODEL_FILE, NUMBER_COLS, train

app = Flask(__name__)

if not MODEL_FILE.exists():
    train()
model = joblib.load(MODEL_FILE)

# field name: (label, minimum, maximum, default)
FIELDS = {
    "cost_price": ("Cost Price (Rs.)", 20, 5000, 1000),
    "competitor_price": ("Competitor Price (Rs.)", 20, 8000, 1300),
    "demand": ("Monthly Demand (units)", 10, 500, 250),
    "stock": ("Stock Available (units)", 5, 1000, 300),
    "rating": ("Customer Rating (2.5 to 5)", 2.5, 5, 4.0),
}


@app.route("/", methods=["GET", "POST"])
def home():
    values = {name: field[3] for name, field in FIELDS.items()}
    values.update(category="Electronics", season="Regular")
    result = error = None

    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            if values["category"] not in CATEGORIES or values["season"] not in SEASONS:
                raise ValueError("Please choose a valid category and season.")
            row = {"category": values["category"], "season": values["season"]}
            for name in NUMBER_COLS:
                label, low, high, _ = FIELDS[name]
                try:
                    number = float(values.get(name, ""))
                except ValueError:
                    raise ValueError(f"{label} must be a number.")
                if not (math.isfinite(number) and low <= number <= high):
                    raise ValueError(f"{label} must be between {low} and {high}.")
                row[name] = number

            price = float(model["pipeline"].predict(pd.DataFrame([row]))[0])
            result = {
                "price": round(price, 2),
                "profit": round(price - row["cost_price"], 2),
                "margin": round((price - row["cost_price"]) / price * 100, 1),
            }
        except ValueError as exc:
            error = str(exc)

    return render_template("index.html", fields=FIELDS, values=values,
                           categories=CATEGORIES, seasons=SEASONS,
                           result=result, error=error, model=model)


if __name__ == "__main__":
    app.run(debug=False)
