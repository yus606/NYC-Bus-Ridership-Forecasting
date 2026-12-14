from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import holidays

RAW = Path("data/raw/mta_hourly_ridership.csv")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

def load_and_aggregate():
    if not RAW.exists():
        raise FileNotFoundError("Run src/download_data.py first.")
    df = pd.read_csv(RAW)
    required = {"transit_timestamp", "bus_route", "ridership"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}. Inspect the current MTA schema.")
    df["transit_timestamp"] = pd.to_datetime(df["transit_timestamp"], errors="coerce")
    df["ridership"] = pd.to_numeric(df["ridership"], errors="coerce")
    df = df.dropna(subset=["transit_timestamp", "bus_route", "ridership"])
    # Sum fare categories to obtain total estimated boardings per route and hour.
    hourly = (df.groupby(["transit_timestamp", "bus_route"], as_index=False)["ridership"]
                .sum()
                .rename(columns={"ridership": "boardings"}))
    hourly = hourly.sort_values(["bus_route", "transit_timestamp"])
    return hourly

def make_features(df):
    parts = []
    for route, group in df.groupby("bus_route"):
        g = group.sort_values("transit_timestamp").copy()
        t = g["transit_timestamp"]
        g["hour"] = t.dt.hour
        g["day_of_week"] = t.dt.dayofweek
        g["month"] = t.dt.month
        g["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
        us_holidays = holidays.US()
        g["is_holiday"] = t.dt.date.map(lambda d: int(d in us_holidays))
        # Lag values are known only from previous time periods.
        g["lag_1h"] = g["boardings"].shift(1)
        g["lag_24h"] = g["boardings"].shift(24)
        g["lag_168h"] = g["boardings"].shift(168)
        g["route"] = route
        parts.append(g)
    result = pd.concat(parts).dropna().copy()
    result["route_code"] = result["route"].astype("category").cat.codes
    return result

def main():
    df = make_features(load_and_aggregate())
    feature_cols = ["hour", "day_of_week", "month", "is_weekend",
                    "is_holiday", "lag_1h", "lag_24h", "lag_168h", "route_code"]
    # Global chronological split: last 20% of timestamps are held out.
    unique_times = np.sort(df["transit_timestamp"].unique())
    cutoff = unique_times[int(len(unique_times) * 0.8)]
    train = df[df["transit_timestamp"] < cutoff]
    test = df[df["transit_timestamp"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Not enough data for a chronological train/test split.")

    # Weekly-pattern baseline: average training boardings by route, weekday and hour.
    train = train.copy()
    test = test.copy()
    train["weekday"] = train["transit_timestamp"].dt.dayofweek
    test["weekday"] = test["transit_timestamp"].dt.dayofweek
    baseline = (train.groupby(["route", "weekday", "hour"])["boardings"]
                    .mean().rename("baseline"))
    test = test.join(baseline, on=["route", "weekday", "hour"])
    test["baseline"] = test["baseline"].fillna(train["boardings"].mean())

    model = GradientBoostingRegressor(random_state=42, n_estimators=150, max_depth=3)
    model.fit(train[feature_cols], train["boardings"])
    test["prediction"] = model.predict(test[feature_cols]).clip(min=0)

    for name, pred in [("Weekly baseline", test["baseline"]),
                       ("Gradient Boosting", test["prediction"])]:
        mae = mean_absolute_error(test["boardings"], pred)
        rmse = mean_squared_error(test["boardings"], pred) ** 0.5
        print(f"{name}: MAE={mae:.2f} | RMSE={rmse:.2f}")

    joblib.dump({"model": model, "features": feature_cols},
                OUT / "gradient_boosting_model.joblib")
    test[["transit_timestamp", "route", "boardings", "baseline", "prediction"]].to_csv(
        OUT / "test_predictions.csv", index=False
    )
    print(f"Saved model and test predictions in {OUT}")

if __name__ == "__main__":
    main()
