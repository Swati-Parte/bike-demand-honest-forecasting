"""Seeded generator for the bike-demand dataset (Project 1).

GENERATION ORDER (fixed; changing it changes the data):
  one random.Random(42) stream, and for each day 1..180, in this order:
    1. temp noise   -> uniform(-2, 2)
    2. rain draw    -> random() < 0.25
    3. demand noise -> uniform(-8, 8)
"""
import hashlib, math, random
import pandas as pd

SEED, N_DAYS = 42, 180

def generate(seed=SEED, n_days=N_DAYS):
    rng = random.Random(seed)
    rows = []
    for day in range(1, n_days + 1):
        weekday = day % 7
        temp = 15 + 10 * math.sin(day / 28) + rng.uniform(-2, 2)   # draw 1
        rain = 1 if rng.random() < 0.25 else 0                      # draw 2
        is_weekday = 1 if weekday < 5 else 0
        demand = max(0, round(40 + 2 * temp - 18 * rain
                              + 10 * is_weekday + rng.uniform(-8, 8)))  # draw 3
        rows.append((day, weekday, is_weekday, round(temp, 4), rain, demand))
    return pd.DataFrame(rows, columns=["day", "weekday", "is_weekday", "temp", "rain", "demand"])

if __name__ == "__main__":
    a, b = generate(), generate()
    assert a.equals(b), "generator is not reproducible!"
    a.to_csv("data/bike_demand.csv", index=False)
    h = hashlib.sha256(open("data/bike_demand.csv", "rb").read()).hexdigest()
    print("rows:", len(a), "| run twice -> identical:", a.equals(b))
    print("sha256:", h)
    open("outputs/data_hash.txt", "w").write(h + "\n")
