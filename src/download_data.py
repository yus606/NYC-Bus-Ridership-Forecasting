import argparse
from pathlib import Path
import pandas as pd
import requests
from io import BytesIO

# Socrata resource IDs for the official NY Open Data datasets.
SOURCES = [
    ("https://data.ny.gov/resource/kv7t-n8in.csv", "2020-2024"),
    ("https://data.ny.gov/resource/gxb3-akrn.csv", "2025-onward"),
]

def fetch_source(url, start, end, routes):
    # Socrata API query; limit rows to the requested dates and optional routes.
    where = (
        f"transit_timestamp >= '{start}T00:00:00' "
        f"AND transit_timestamp < '{(pd.Timestamp(end) + pd.Timedelta(days=1)).date()}T00:00:00'"
    )
    if routes:
        quoted = ",".join("'" + r.replace("'", "''") + "'" for r in routes)
        where += f" AND bus_route in ({quoted})"

    params = {
        "$where": where,
        "$limit": 500000,
        "$order": "transit_timestamp",
    }
    print(f"Downloading from {url} ...")
    response = requests.get(url, params=params, timeout=180)
    response.raise_for_status()
    df = pd.read_csv(BytesIO(response.content))
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--routes", default="", help="Comma-separated routes, e.g. M15,BX12")
    args = parser.parse_args()
    routes = [r.strip() for r in args.routes.split(",") if r.strip()]

    chunks = []
    for url, label in SOURCES:
        # Avoid querying the 2025 dataset for a period before 2025, and vice versa.
        if label == "2020-2024" and args.start[:4] > "2024":
            continue
        if label == "2025-onward" and args.end[:4] < "2025":
            continue
        chunks.append(fetch_source(url, args.start, args.end, routes))

    if not chunks:
        raise RuntimeError("No source matched the selected date range.")
    df = pd.concat(chunks, ignore_index=True)
    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "mta_hourly_ridership.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows to {path}")

if __name__ == "__main__":
    main()
