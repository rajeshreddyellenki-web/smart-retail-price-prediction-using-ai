"""Creates a sample (synthetic) retail dataset: data/retail_data.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "retail_data.csv"

# category: (lowest cost, highest cost, usual profit margin), amounts in rupees
CATEGORIES = {
    "Electronics": (500, 5000, 0.18),
    "Clothing": (200, 2000, 0.45),
    "Grocery": (20, 500, 0.12),
    "Home & Kitchen": (150, 3000, 0.30),
    "Beauty": (100, 1500, 0.40),
}
SEASONS = {"Regular": 1.00, "Festival": 1.08, "Clearance": 0.88}


def generate(rows=2000, seed=42):
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(rows):
        category = str(rng.choice(list(CATEGORIES)))
        low, high, margin = CATEGORIES[category]
        season = str(rng.choice(list(SEASONS), p=[0.6, 0.25, 0.15]))

        cost = rng.uniform(low, high)
        competitor = cost * (1 + margin) * rng.normal(1.0, 0.07)
        demand = int(rng.integers(10, 501))   # units sold per month
        stock = int(rng.integers(5, 1001))    # units in stock
        rating = round(float(rng.uniform(2.5, 5.0)), 1)

        # Pricing rule used to create the sample data
        price = 0.5 * cost * (1 + margin) + 0.5 * competitor
        price *= SEASONS[season]
        price *= 1 + 0.08 * (demand - 250) / 500   # high demand -> higher price
        price *= 1 - 0.06 * (stock - 500) / 1000   # excess stock -> lower price
        price *= 1 + 0.03 * (rating - 3.75)        # good rating -> higher price
        price *= rng.normal(1.0, 0.03)             # random market noise

        records.append([category, season, round(cost, 2), round(competitor, 2),
                        demand, stock, rating, round(price, 2)])

    columns = ["category", "season", "cost_price", "competitor_price",
               "demand", "stock", "rating", "selling_price"]
    df = pd.DataFrame(records, columns=columns)
    DATA_FILE.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_FILE, index=False)
    return df


if __name__ == "__main__":
    df = generate()
    print(f"Saved {len(df)} rows to {DATA_FILE}")
