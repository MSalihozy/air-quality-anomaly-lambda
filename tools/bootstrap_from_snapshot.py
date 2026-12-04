"""
Materialises the working data directory from the frozen snapshot.

The snapshot stores one row per measurement. Two columns that the original
Spark sink kept as partition keys (city, parameter) are reconstructed here if
absent: `parameter` from the event identifier, `city` from the station
coordinates. Run once after cloning:

    python -m tools.bootstrap_from_snapshot
"""
import re
import sys
import pathlib
import pandas as pd

SNAPSHOT = pathlib.Path("data/snapshot/aqicn_events_snapshot.parquet")
EVENTS = pathlib.Path("data/raw_parquet/events")

# Reference coordinates of the thirteen monitored metropolises.
CITY_CENTRES = {
    "Istanbul": (41.01, 28.98), "Ankara": (39.93, 32.86),
    "Antalya": (36.90, 30.70), "Erzurum": (39.90, 41.27),
    "Konya": (37.87, 32.49), "Bursa": (40.18, 29.07),
    "Berlin": (52.52, 13.40), "Paris": (48.86, 2.35),
    "London": (51.51, -0.13), "Delhi": (28.61, 77.21),
    "Mumbai": (19.08, 72.88), "Los_Angeles": (34.05, -118.24),
    "Houston": (29.76, -95.37),
}


def nearest_city(lat, lon):
    return min(CITY_CENTRES,
               key=lambda c: (lat - CITY_CENTRES[c][0]) ** 2
                           + (lon - CITY_CENTRES[c][1]) ** 2)


def main():
    if not SNAPSHOT.exists():
        sys.exit(f"Snapshot not found: {SNAPSHOT}")

    df = pd.read_parquet(SNAPSHOT)
    repaired = []

    if "parameter" not in df.columns:
        df["parameter"] = df["event_id"].astype(str).str.split(":").str[2]
        repaired.append("parameter")

    if "city" not in df.columns:
        stations = df.drop_duplicates("station_id")[["station_id", "lat", "lon"]].copy()
        stations["city"] = [nearest_city(r.lat, r.lon) for r in stations.itertuples()]
        df = df.merge(stations[["station_id", "city"]], on="station_id", how="left")
        repaired.append("city")

    if repaired:
        lead = ["city", "parameter"]
        df = df[lead + [c for c in df.columns if c not in lead]]
        df.to_parquet(SNAPSHOT, compression="snappy", index=False)
        print(f"Snapshot repaired: reconstructed {', '.join(repaired)}")

    EVENTS.mkdir(parents=True, exist_ok=True)
    for city, group in df.groupby("city"):
        slug = re.sub(r"[^A-Za-z0-9_]", "_", str(city))
        group.to_parquet(EVENTS / f"part-{slug}.parquet", index=False)

    print(f"{len(df):,} measurements written to {EVENTS} "
          f"({df['station_id'].nunique()} stations, {df['city'].nunique()} cities)")
    print("Next: python -m tools.verify_paper_numbers")


if __name__ == "__main__":
    main()
