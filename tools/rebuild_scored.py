"""
Regenerates the scored Parquet index from the frozen snapshot.

The live scorer consumes a rolling six-hour window and publishes alerts to
Kafka. This script applies the identical scoring functions to the whole
snapshot in a single pass and writes the result to data/raw_parquet/scored,
so that the operator dashboard can be reproduced offline with no broker
running.

    python -m tools.rebuild_scored
"""
import os
import sys
import shutil
import pathlib

# Widen the scorer's lookback so that the archived window is retained.
os.environ.setdefault("SCORER_LOOKBACK_HOURS", "100000")

from speed_layer.mini_batch_scorer import (  # noqa: E402
    load_models, score_recent_events, write_scored_parquet, SCORED_PATH,
)

EVENTS = pathlib.Path("data/raw_parquet/events")


def main():
    if not EVENTS.exists():
        sys.exit("Events not found. Run: python -m tools.bootstrap_from_snapshot")

    out = pathlib.Path(SCORED_PATH)
    if out.exists():
        shutil.rmtree(out)

    models = load_models()
    scored = score_recent_events(models, None)
    if scored is None or scored.empty:
        sys.exit("Scoring produced no rows.")

    write_scored_parquet(scored)

    n_if = int(scored["is_anomaly_if"].sum())
    n_lstm = int(scored["is_anomaly_lstm"].fillna(False).sum())
    both = int((scored["is_anomaly_if"] & scored["is_anomaly_lstm"].fillna(False)).sum())
    print(f"\nScored {len(scored):,} station-hour records -> {out}")
    print(f"  Isolation Forest anomalies : {n_if}")
    print(f"  LSTM Autoencoder anomalies : {n_lstm}")
    print(f"  Intersection               : {both}")


if __name__ == "__main__":
    main()
